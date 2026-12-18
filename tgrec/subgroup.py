"""Warm / cold split of test NDCG@10 for the SASRec and static-GNN models, on the same rows as tgrec.

warm = the row's user has at least one train interaction (is a node of the train graph); cold = not.
Configs are chosen on mean valid NDCG@10 over seeds, as everywhere else:
  SASRec-CE (seqrl/runs/<ds>/ce_s*), SASRec+GRPO (best grpo_* method/config in seqrl/runs_sweep),
  LightGCN / NGCF (gnn_rec/runs; test uses the train+valid graph).
Writes subgroup.json.
"""
import glob
import importlib.util
import json
import os
import sys

import numpy as np
import torch

from data import Stream

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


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


def split_mean(vals, warm):
    return {"all": vals.mean().item(), "warm": vals[warm].mean().item(), "cold": vals[~warm].mean().item()}


out = {}
for ds in ["Industrial", "Office", "Toys"]:
    S = Stream(ds, dev)
    sd = sq.SeqData(f"{ROOT}/data/Amazon", ds, device=dev)
    seq, tgt = sd.splits["test"]
    warm = S.warm[sd.users["test"]]
    res = {"cold_frac": (~warm).float().mean().item()}

    grpo = [c for c in glob.glob(f"{ROOT}/seqrl/runs_sweep/{ds}/grpo_*/*")]
    best_grpo = max(grpo, key=mean_valid)
    sas = {"SASRec-CE": [f"{ROOT}/seqrl/runs/{ds}/ce_s{s}/best.pt" for s in range(3)],
           "SASRec+GRPO": sorted(glob.glob(f"{best_grpo}/s*/best.pt"))}
    for name, cks in sas.items():
        per = []
        for ck in cks:
            model, _ = sq.load_ckpt(ck, sd.n_items, dev)
            model.eval()
            with torch.no_grad():
                per.append(torch.cat([ndcg_rows(model(seq[i:i + 1024]), tgt[i:i + 1024]) for i in range(0, len(tgt), 1024)]))
        res[name] = split_mean(torch.stack(per).mean(0), warm)
    res["SASRec+GRPO"]["config"] = os.path.relpath(best_grpo, f"{ROOT}/seqrl/runs_sweep/{ds}")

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
        res[label] = split_mean(torch.stack(per).mean(0), warm)
    out[ds] = res
    print(ds, json.dumps(res))
json.dump(out, open(f"{HERE}/subgroup.json", "w"), indent=2)
