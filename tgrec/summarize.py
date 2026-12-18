"""One table per dataset: sequential (seqrl), static graph (gnn_rec) and temporal graph (tgrec) recommenders.
Same test rows, full ranking; every learned model's config is chosen on mean valid NDCG@10 over seeds.
Warm / cold NDCG@10 of seqrl / gnn_rec models come from subgroup.json (python subgroup.py).

python summarize.py --md results.md
"""
import argparse
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
p = argparse.ArgumentParser()
p.add_argument("--md", default="")
args = p.parse_args()
sub = json.load(open(f"{HERE}/subgroup.json")) if os.path.exists(f"{HERE}/subgroup.json") else {}


def results(conf_dir):
    return [json.load(open(f)) for f in sorted(glob.glob(f"{conf_dir}/s*/result.json"))]


def best_conf(confs):
    confs = [c for c in confs if results(c)]
    return max(confs, key=lambda c: np.mean([r["valid"]["NDCG@10"] for r in results(c)])) if confs else None


def row(name, conf, rs, warm=None, cold=None):
    t = lambda k: np.mean([r["test"][k] for r in rs])
    sd = np.std([r["test"]["NDCG@10"] for r in rs])
    if warm is None and "warm_NDCG@10" in rs[0]["test"]:
        warm, cold = t("warm_NDCG@10"), t("cold_NDCG@10")
    f = lambda x: "-" if x is None else f"{x:.4f}"
    return (f"| {name} | {conf} | {len(rs)} | {np.mean([r['valid']['NDCG@10'] for r in rs]):.4f} | {t('HR@10'):.4f} | "
            f"{t('NDCG@10'):.4f}±{sd:.4f} | {f(warm)} | {f(cold)} | {t('Cov@10'):.3f} | {t('Tail@10'):.3f} | {t('ARP@10'):.1f} |")


lines = []
for ds in ["Industrial", "Office", "Toys"]:
    sg = sub.get(ds, {})
    lines += [f"\n### {ds} (test; cold = users with no train interaction, {sg.get('cold_frac', float('nan')):.1%} of test rows)\n",
              "| family / model | config | n | valid NDCG@10 | HR@10 | NDCG@10 | warm NDCG@10 | cold NDCG@10 | Cov@10 | Tail@10 | ARP@10 |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    g = lambda k, part: sg.get(k, {}).get(part)
    # sequential
    rs = [json.load(open(f)) for f in sorted(glob.glob(f"{ROOT}/seqrl/runs/{ds}/ce_s*/result.json"))]
    lines.append(row("seq: SASRec-CE", "-", rs, g("SASRec-CE", "warm"), g("SASRec-CE", "cold")))
    c = best_conf(glob.glob(f"{ROOT}/seqrl/runs_sweep/{ds}/grpo_*/*"))
    lines.append(row("seq: SASRec+GRPO", os.path.relpath(c, f"{ROOT}/seqrl/runs_sweep/{ds}"), results(c),
                     g("SASRec+GRPO", "warm"), g("SASRec+GRPO", "cold")))
    # static graph
    for m, label in (("lightgcn", "LightGCN"), ("ngcf", "NGCF")):
        c = best_conf(glob.glob(f"{ROOT}/gnn_rec/runs/{ds}/{m}/*"))
        lines.append(row(f"static graph: {label}", os.path.basename(c), results(c), g(label, "warm"), g(label, "cold")))
    # temporal graph (non-learned baselines + models)
    for m, label in (("pop", "Pop"), ("edgebank", "EdgeBank"), ("jodie", "JODIE"), ("tgn", "TGN"), ("graphmixer", "GraphMixer")):
        c = best_conf(glob.glob(f"{HERE}/runs/{ds}/{m}/*"))
        if c:
            lines.append(row(("baseline: " if m in ("pop", "edgebank") else "temporal graph: ") + label, os.path.basename(c), results(c)))
text = "\n".join(lines)
print(text)
if args.md:
    open(args.md, "w").write(text + "\n")
