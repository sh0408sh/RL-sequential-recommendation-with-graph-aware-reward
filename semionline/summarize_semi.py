"""Semi-online results. The first --n_dev scored blocks select each method's config (mean NDCG@10 over seeds and
dev blocks); the later blocks are reported (mean over blocks and seeds), plus every block of the chosen config.

python summarize_semi.py --md results.md
"""
import argparse
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
p = argparse.ArgumentParser()
p.add_argument("--n_dev", type=int, default=2)
p.add_argument("--md", default="")
args = p.parse_args()
ORDER = ["none", "ce", "dpo", "grpo_hit", "grpo_ppr_incl", "grpo_ppr_prev", "grpo_lgcn_incl", "grpo_lgcn_prev", "grpo_tg_jodie", "grpo_tg_tgn", "grpo_tg_graphmixer"]
COLS = ["NDCG@10", "HR@10", "warm_NDCG@10", "cold_NDCG@10", "same_day_NDCG@10", "later_NDCG@10", "Tail@10", "ARP@10"]


def load(conf):
    return [json.load(open(f))["blocks"] for f in sorted(glob.glob(f"{conf}/s*/result.json"))]


def agg(runs, sl, col):
    return float(np.mean([np.mean([b[col] for b in r[sl]]) for r in runs]))


lines = []
for ds in ["Industrial", "Office", "Toys"]:
    chosen = {}
    for m in ORDER:
        confs = [c for c in glob.glob(f"{HERE}/runs/{ds}/{m}/*") if load(c)]
        if confs:
            c = max(confs, key=lambda c: agg(load(c), slice(0, args.n_dev), "NDCG@10"))
            chosen[m] = (os.path.basename(c), load(c))
    if not chosen:
        continue
    blocks = [b["block"] for b in next(iter(chosen.values()))[1][0]]
    test = slice(args.n_dev, None)
    base = {k: agg(chosen["none"][1], test, k) for k in COLS} if "none" in chosen else None
    lines += [f"\n### {ds} (dev blocks {', '.join(blocks[:args.n_dev])}; reported blocks {', '.join(blocks[args.n_dev:])})\n",
              "| method | config | seeds | dev NDCG@10 | " + " | ".join(COLS) + " | vs none |",
              "|" + "---|" * (len(COLS) + 5)]
    for m, (conf, runs) in chosen.items():
        v = {k: agg(runs, test, k) for k in COLS}
        sd = np.std([np.mean([b["NDCG@10"] for b in r[test]]) for r in runs])
        cells = [f"{v[k]:.1f}" if k == "ARP@10" else (f"{v[k]:.4f}±{sd:.4f}" if k == "NDCG@10" else f"{v[k]:.4f}") for k in COLS]
        rel = f"{(v['NDCG@10'] / base['NDCG@10'] - 1) * 100:+.1f}%" if base and m != "none" else "-"
        lines.append(f"| {m} | {conf} | {len(runs)} | {agg(runs, slice(0, args.n_dev), 'NDCG@10'):.4f} | " + " | ".join(cells) + f" | {rel} |")
    lines += [f"\nNDCG@10 per block (chosen configs; Tail@10 in brackets)\n",
              "| method | " + " | ".join(blocks) + " |", "|" + "---|" * (len(blocks) + 1)]
    for m, (conf, runs) in chosen.items():
        cells = [f"{np.mean([r[i]['NDCG@10'] for r in runs]):.4f} ({np.mean([r[i]['Tail@10'] for r in runs]):.2f})" for i in range(len(blocks))]
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
text = "\n".join(lines)
print(text)
if args.md:
    open(args.md, "w").write(text + "\n")
