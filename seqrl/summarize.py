"""Aggregate runs/<dataset>/<method>_s<seed>/result.json into mean +- std tables (test split).

python summarize.py [--root runs] [--split test] [--md results.md]
"""
import argparse
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--root", default="runs")
p.add_argument("--split", default="test")
p.add_argument("--md", default="")
args = p.parse_args()

ORDER = ["bce", "ce", "ce_cont", "dpo_rand", "dpo_hard", "sdpo_hard",
         "grpo_hit", "grpo_hit_topk", "grpo_rank_topk", "grpo_sim"]
COLS = ["HR@10", "NDCG@10", "HR@20", "NDCG@20", "Cov@10", "Tail@10", "ARP@10"]

res = defaultdict(lambda: defaultdict(list))  # ds -> method -> [metrics]
epochs = defaultdict(lambda: defaultdict(list))
for f in glob.glob(f"{args.root}/*/*/result.json"):
    ds = f.split(os.sep)[-3]
    m = re.match(r"(.+)_s(\d+)$", f.split(os.sep)[-2]).group(1)
    r = json.load(open(f))
    res[ds][m].append(r[args.split])
    epochs[ds][m].append(r["best_epoch"])

lines = []
for ds in sorted(res):
    lines.append(f"\n### {ds} ({args.split})\n")
    lines.append("| method | n | " + " | ".join(COLS) + " | best_ep |")
    lines.append("|" + "---|" * (len(COLS) + 3))
    base = res[ds].get("ce")
    for m in [x for x in ORDER if x in res[ds]] + sorted(set(res[ds]) - set(ORDER)):
        rs = res[ds][m]
        cells = []
        for c in COLS:
            v = np.array([r[c] for r in rs])
            s = f"{v.mean():.4f}±{v.std():.4f}" if c != "ARP@10" else f"{v.mean():.1f}"
            if base and c == "NDCG@10" and m != "ce":
                b = np.mean([r[c] for r in base])
                s += f" ({(v.mean() / b - 1) * 100:+.1f}%)"
            cells.append(s)
        lines.append(f"| {m} | {len(rs)} | " + " | ".join(cells) + f" | {epochs[ds][m]} |")
out = "\n".join(lines)
print(out)
if args.md:
    open(args.md, "w").write(out + "\n")
