"""Pick each model's config by mean valid NDCG@10 over seeds; print test (trainval graph) next to the seqrl
SASRec / GRPO results on the same rows. Yelp has no test split, so its valid numbers are shown (optimistic).

python summarize.py [--md results.md] [--all]
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--root", default="runs")
p.add_argument("--seqrl", default="../seqrl")
p.add_argument("--md", default="")
p.add_argument("--all", action="store_true")
args = p.parse_args()

COLS = ["HR@10", "NDCG@10", "NDCG@20", "mask_HR@10", "mask_NDCG@10", "Cov@10", "Tail@10", "ARP@10"]
runs = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
for f in glob.glob(f"{args.root}/*/*/*/s*/result.json"):
    ds, m, conf = f.split(os.sep)[-5:-2]
    runs[ds][m][conf].append(json.load(open(f)))

# seqrl references on the same eval rows (test split, no masking): SASRec-CE and the best GRPO config on valid
ref = defaultdict(dict)
for ds in ["Industrial", "Office", "Toys"]:
    ce = [json.load(open(f)) for f in glob.glob(f"{args.seqrl}/runs/{ds}/ce_s*/result.json")]
    if ce:
        ref[ds]["SASRec-CE"] = ("-", ce)
    best = None
    for d in glob.glob(f"{args.seqrl}/runs_sweep/{ds}/grpo_*/*"):
        rs = [json.load(open(f)) for f in glob.glob(f"{d}/s*/result.json")]
        if rs and (best is None or np.mean([r["valid"]["NDCG@10"] for r in rs]) > best[0]):
            best = (np.mean([r["valid"]["NDCG@10"] for r in rs]), os.path.relpath(d, f"{args.seqrl}/runs_sweep/{ds}"), rs)
    if best:
        ref[ds]["SASRec+GRPO"] = (best[1], best[2])


def cell(rs, split, c):
    v = np.array([r[split].get(c, np.nan) for r in rs])
    if np.isnan(v).all():
        return "-"
    return f"{np.nanmean(v):.1f}" if c == "ARP@10" else f"{np.nanmean(v):.4f}±{np.nanstd(v):.4f}"


lines = []
for ds in sorted(runs):
    split = "test" if "test" in next(iter(next(iter(runs[ds].values())).values()))[0] else "valid"
    cold = np.mean([r["cold_valid_users"] for m in runs[ds].values() for c in m.values() for r in c])
    lines += [f"\n### {ds} ({split}; {cold * 100:.1f}% of valid rows have users with no train edge)\n",
              "| model | config | n | valid NDCG@10 | " + " | ".join(COLS) + " | best_ep |", "|" + "---|" * (len(COLS) + 5)]
    for name, (conf, rs) in ref.get(ds, {}).items():
        lines.append(f"| {name} | {conf} | {len(rs)} | {np.mean([r['valid']['NDCG@10'] for r in rs]):.4f} | "
                     + " | ".join(cell(rs, split, c) for c in COLS) + f" | {[r['best_epoch'] for r in rs]} |")
    for m in sorted(runs[ds]):
        confs = runs[ds][m]
        best = max(confs, key=lambda c: np.mean([r["valid"]["NDCG@10"] for r in confs[c]]))
        for c in (sorted(confs) if args.all else [best]):
            rs = confs[c]
            tag = c + (" *" if args.all and c == best else "")
            lines.append(f"| {m} | {tag} | {len(rs)} | {np.mean([r['valid']['NDCG@10'] for r in rs]):.4f} | "
                         + " | ".join(cell(rs, split, col) for col in COLS) + f" | {[r['best_epoch'] for r in rs]} |")
out = "\n".join(lines)
print(out)
if args.md:
    open(args.md, "w").write(out + "\n")
