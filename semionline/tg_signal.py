"""Per-row temporal graph signal g_t for the semi-online protocol.

A temporal graph model (tgrec: jodie / tgn / graphmixer, config chosen in the offline tgrec grid) is trained on
the edges before B0 with early stopping on B0, then streams B0, B1, ... with frozen weights:
for every row it predicts from the state built by all earlier edges only, then adds the edge (predict-then-update).
So g_t(row, i) uses only interactions strictly before the row (no own-target or future leakage):
    g_t(row, i) = exp(s_t(u, i) - max_j s_t(u, j)) for the top-K items, 0 otherwise.
Saved to signals/<ds>/tg_<model>.pt.

python tg_signal.py --dataset Toys --model graphmixer
"""
import argparse
import glob
import json
import os
import subprocess
import sys

import numpy as np

from common import HERE, ROOT, Rows, make_blocks

p = argparse.ArgumentParser()
p.add_argument("--dataset", default="Toys")
p.add_argument("--model", choices=["jodie", "tgn", "graphmixer"], required=True)
p.add_argument("--start", default="2017Q2")
p.add_argument("--min_rows", type=int, default=1000)
p.add_argument("--epochs", type=int, default=40)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--lr", type=float, default=0, help="0 = the offline grid's choice")
p.add_argument("--patience", type=int, default=5)
args = p.parse_args()

R = Rows(args.dataset, "cpu")
_, blocks = make_blocks(R.ts, args.start, args.min_rows)
cut = f"{blocks[0]['t0']},{blocks[0]['t1']}"

# config of the offline tgrec grid with the best mean valid NDCG@10
tg = os.path.join(ROOT, "tgrec")
confs = glob.glob(f"{tg}/runs/{args.dataset}/{args.model}/*")
best = max(confs, key=lambda c: np.mean([json.load(open(f))["valid"]["NDCG@10"] for f in glob.glob(f"{c}/s*/result.json")]))
a = json.load(open(glob.glob(f"{best}/s*/result.json")[0]))["args"]
out = os.path.join(HERE, "tg_runs", args.dataset, args.model, f"s{args.seed}")
cmd = [sys.executable, "train.py", "--dataset", args.dataset, "--model", args.model, "--lr", str(args.lr or a["lr"]), "--patience", str(args.patience),
       "--K", str(a["K"]), "--dim", str(a["dim"]), "--epochs", str(args.epochs), "--seed", str(args.seed),
       "--cut", cut, "--out", out, "--dump_g", os.path.join(HERE, "signals", args.dataset, f"tg_{args.model}.pt")]
print(" ".join(cmd), flush=True)
subprocess.run(cmd, cwd=tg, check=True)
