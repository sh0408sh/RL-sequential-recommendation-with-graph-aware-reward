"""Subgroup analysis of every experiment on the same test rows.

Groups of test rows:
  user  : warm = the user has a train interaction, cold = not (as in subgroup.py)
  hist  : history length in the SASRec input (1 / 2-3 / 4-6 / 7-10)
  item  : the target's train popularity: head = top-20% items by train-target count, tail = the rest

Models (config chosen on mean valid NDCG@10 over seeds, per-row NDCG@10 averaged over seeds):
  seqrl : bce, ce (stage 1) and every method in seqrl/runs_sweep
  gnn   : LightGCN, NGCF (test on the train+valid graph)
  tgrec : JODIE, TGN, GraphMixer, Pop, EdgeBank. Only the user split is available (from result.json).
Writes subgroup_all.json and subgroup_all.md.

CUDA_VISIBLE_DEVICES=0 python subgroup_all.py
"""
import glob
import importlib.util
import json
import os

import numpy as np
import torch

from data import Stream

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
METHODS = ["ce_cont", "dpo_rand", "dpo_hard", "sdpo_hard", "grpo_hit", "grpo_hit_topk", "grpo_rank_topk",
           "grpo_sim", "grpo_ppr", "grpo_lgcn", "ce_graph_ppr", "ce_graph_lgcn"]
HIST = [(1, 1), (2, 3), (4, 6), (7, 10)]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sq = load("sq_core", f"{ROOT}/seqrl/core.py")
gn = load("gn_core", f"{ROOT}/gnn_rec/core.py")
dev = "cuda"


def mean_valid(conf_dir):
    fs = glob.glob(f"{conf_dir}/s*/result.json")
    return np.mean([json.load(open(f))["valid"]["NDCG@10"] for f in fs]) if fs else -1


def ndcg_rows(scores, tgt):
    top = scores.topk(10, dim=1).indices
    hit = top == tgt[:, None]
    rank = torch.where(hit.any(1), hit.float().argmax(1), torch.full_like(tgt, 10 ** 6))
    return (rank < 10).float() / torch.log2(rank.float() + 2)


out, md = {}, []
for ds in ["Industrial", "Office", "Toys"]:
    S = Stream(ds, dev)
    sd = sq.SeqData(f"{ROOT}/data/Amazon", ds, device=dev)
    seq, tgt = sd.splits["test"]
    hl = (seq != sd.n_items).sum(1)
    head_items = sd.pop.argsort(descending=True)[: int(0.2 * sd.n_items)]
    is_head = torch.zeros(sd.n_items, dtype=torch.bool, device=dev)
    is_head[head_items] = True
    masks = {"warm": S.warm[sd.users["test"]]}
    masks["cold"] = ~masks["warm"]
    for a, b in HIST:
        masks[f"h{a}-{b}" if a != b else f"h{a}"] = (hl >= a) & (hl <= b)
    masks["head"] = is_head[tgt]
    masks["tail"] = ~masks["head"]
    frac = {k: m.float().mean().item() for k, m in masks.items()}
    # how the groups overlap: history length / head share among cold and warm rows
    frac["hist_mean_warm"] = hl[masks["warm"]].float().mean().item()
    frac["hist_mean_cold"] = hl[masks["cold"]].float().mean().item()
    frac["head_share_warm"] = masks["head"][masks["warm"]].float().mean().item()
    frac["head_share_cold"] = masks["head"][masks["cold"]].float().mean().item()

    def summarize(per_seed):
        v = torch.stack(per_seed).mean(0)
        return {"all": v.mean().item(), **{k: v[m].mean().item() for k, m in masks.items()}}

    res = {"frac": frac, "models": {}}
    sas = {"bce": ("-", [f"{ROOT}/seqrl/runs/{ds}/bce_s{s}/best.pt" for s in range(3)]),
           "ce": ("-", [f"{ROOT}/seqrl/runs/{ds}/ce_s{s}/best.pt" for s in range(3)])}
    for m in METHODS:
        confs = glob.glob(f"{ROOT}/seqrl/runs_sweep/{ds}/{m}/*")
        if confs:
            c = max(confs, key=mean_valid)
            sas[m] = (os.path.basename(c), sorted(glob.glob(f"{c}/s*/best.pt")))
    for name, (conf, cks) in sas.items():
        per = []
        for ck in cks:
            model, _ = sq.load_ckpt(ck, sd.n_items, dev)
            model.eval()
            with torch.no_grad():
                per.append(torch.cat([ndcg_rows(model(seq[i:i + 1024]), tgt[i:i + 1024]) for i in range(0, len(tgt), 1024)]))
        res["models"][name] = {"family": "seq", "config": conf, "n": len(cks), **summarize(per)}

    gd = gn.GraphData(ds, dev)
    users, gt = gd.eval["test"]
    assert torch.equal(gt, tgt) and torch.equal(users, sd.users["test"])
    for mname, label in (("lightgcn", "LightGCN"), ("ngcf", "NGCF")):
        best = max(glob.glob(f"{ROOT}/gnn_rec/runs/{ds}/{mname}/*"), key=mean_valid)
        per = []
        for ckp in sorted(glob.glob(f"{best}/s*/best.pt")):
            ck = torch.load(ckp, map_location=dev)
            model = gn.build_model(mname, gd, ck["cfg"]).to(dev)
            model.load_state_dict(ck["state_dict"])
            model.eval()
            with torch.no_grad():
                Ue, Ie = model.propagate(gd.adj["trainval"])
                per.append(torch.cat([ndcg_rows(Ue[users[i:i + 2048]] @ Ie.T, gt[i:i + 2048]) for i in range(0, len(gt), 2048)]))
        res["models"][label] = {"family": "static graph", "config": os.path.basename(best), "n": len(per), **summarize(per)}

    for m, label in (("pop", "Pop"), ("edgebank", "EdgeBank"), ("jodie", "JODIE"), ("tgn", "TGN"), ("graphmixer", "GraphMixer")):
        confs = glob.glob(f"{HERE}/runs/{ds}/{m}/*")
        c = max(confs, key=mean_valid)
        rs = [json.load(open(f))["test"] for f in sorted(glob.glob(f"{c}/s*/result.json"))]
        res["models"][label] = {"family": "baseline" if m in ("pop", "edgebank") else "temporal graph",
                                "config": os.path.basename(c), "n": len(rs),
                                "all": float(np.mean([r["NDCG@10"] for r in rs])),
                                "warm": float(np.mean([r["warm_NDCG@10"] for r in rs])),
                                "cold": float(np.mean([r["cold_NDCG@10"] for r in rs]))}
    out[ds] = res

    # markdown: NDCG@10 per group, and the change vs CE in each group
    keys = list(masks)
    ce = res["models"]["ce"]
    md += [f"\n### {ds}\n",
           "rows: " + ", ".join(f"{k} {frac[k]:.1%}" for k in keys)
           + f" | mean history warm {frac['hist_mean_warm']:.2f} / cold {frac['hist_mean_cold']:.2f}"
           + f" | head-target share warm {frac['head_share_warm']:.1%} / cold {frac['head_share_cold']:.1%}\n",
           "| model | config | all | " + " | ".join(keys) + " | Δwarm vs CE | Δcold vs CE |",
           "|" + "---|" * (len(keys) + 5)]
    for name, r in res["models"].items():
        cells = [f"{r[k]:.4f}" if k in r else "-" for k in keys]
        dw = "-" if name == "ce" else f"{(r['warm'] / ce['warm'] - 1) * 100:+.1f}%"
        dc = "-" if name == "ce" else f"{(r['cold'] / ce['cold'] - 1) * 100:+.1f}%"
        md.append(f"| {name} | {r['config']} | {r['all']:.4f} | " + " | ".join(cells) + f" | {dw} | {dc} |")
    print("\n".join(md[-(len(res['models']) + 4):]), flush=True)

json.dump(out, open(f"{HERE}/subgroup_all.json", "w"), indent=2)
open(f"{HERE}/subgroup_all.md", "w").write("\n".join(md) + "\n")
