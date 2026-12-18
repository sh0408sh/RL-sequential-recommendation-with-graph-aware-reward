"""Select each method's config by mean valid NDCG@10 over seeds, report its test metrics.

python sweep_summary.py [--root runs_sweep] [--base runs] [--md sweep_results.md] [--all]
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--root", default="runs_sweep")
p.add_argument("--base", default="runs", help="stage-1 runs (bce, ce) for reference rows")
p.add_argument("--md", default="")
p.add_argument("--all", action="store_true", help="also print every config")
args = p.parse_args()

ORDER = ["bce", "ce", "ce_cont", "dpo_rand", "dpo_hard", "sdpo_hard",
         "grpo_hit", "grpo_hit_topk", "grpo_rank_topk", "grpo_sim",
         "grpo_ppr", "grpo_lgcn", "ce_graph_ppr", "ce_graph_lgcn",
         "grpo_tg_jodie", "grpo_tg_tgn", "grpo_tg_graphmixer"]
COLS = ["HR@10", "NDCG@10", "NDCG@20", "Cov@10", "Tail@10", "ARP@10"]

runs = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))  # ds -> method -> conf -> [result]
for f in glob.glob(f"{args.root}/*/*/*/s*/result.json"):
    ds, m, conf = f.split(os.sep)[-5:-2]
    runs[ds][m][conf].append(json.load(open(f)))
for f in glob.glob(f"{args.base}/*/*_s*/result.json"):
    ds, name = f.split(os.sep)[-3:-1]
    m = name.rsplit("_s", 1)[0]
    if m in ("bce", "ce"):
        runs[ds][m]["-"].append(json.load(open(f)))


def mean(rs, split, c):
    return float(np.mean([r[split][c] for r in rs]))


lines = []
for ds in sorted(runs):
    base = mean(runs[ds]["ce"]["-"], "test", "NDCG@10") if "ce" in runs[ds] else None
    lines += [f"\n### {ds} (config chosen on valid NDCG@10, test shown)\n",
              "| method | config | n | valid NDCG@10 | " + " | ".join(COLS) + " | best_ep |",
              "|" + "---|" * (len(COLS) + 5)]
    for m in [x for x in ORDER if x in runs[ds]]:
        confs = runs[ds][m]
        best = max(confs, key=lambda c: mean(confs[c], "valid", "NDCG@10"))
        show = sorted(confs) if args.all else [best]
        for c in show:
            rs = confs[c]
            cells = []
            for col in COLS:
                v = np.array([r["test"][col] for r in rs])
                s = f"{v.mean():.1f}" if col == "ARP@10" else f"{v.mean():.4f}±{v.std():.4f}"
                if col == "NDCG@10" and base and m != "ce":
                    s += f" ({(v.mean() / base - 1) * 100:+.1f}%)"
                cells.append(s)
            tag = c + (" *" if args.all and c == best else "")
            lines.append(f"| {m} | {tag} | {len(rs)} | {mean(rs, 'valid', 'NDCG@10'):.4f} | "
                         + " | ".join(cells) + f" | {[r['best_epoch'] for r in rs]} |")
out = "\n".join(lines)
print(out)
if args.md:
    open(args.md, "w").write(out + "\n")
