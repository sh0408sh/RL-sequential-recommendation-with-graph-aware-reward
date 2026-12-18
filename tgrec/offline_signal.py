"""Per-row temporal graph signal for the offline seqrl experiment (GRPO with r = hit + lam (1-hit) g_t).

Uses the finished offline run (config with the best mean valid NDCG@10, seed 0, like the LightGCN reward) and
streams train -> valid -> test once with its weights: every row is scored from the state built by the edges
before it, then its edge is added. So g_t has no future / own-target leakage through the graph state, but the
weights were trained on the train targets (the same as the static LightGCN reward).
Writes ../seqrl/graph_cache/<ds>/tg_<model>_rows.pt (idx / val [R, K] over all train + valid + test rows).

python offline_signal.py --dataset Toys --model graphmixer
"""
import argparse
import glob
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
p = argparse.ArgumentParser()
p.add_argument("--dataset", default="Toys")
p.add_argument("--model", choices=["jodie", "tgn", "graphmixer"], required=True)
args = p.parse_args()

confs = glob.glob(f"{HERE}/runs/{args.dataset}/{args.model}/*")
best = max(confs, key=lambda c: np.mean([json.load(open(f))["valid"]["NDCG@10"] for f in glob.glob(f"{c}/s*/result.json")]))
a = json.load(open(f"{best}/s0/result.json"))["args"]
out_g = os.path.join(os.path.dirname(HERE), "seqrl", "graph_cache", args.dataset, f"tg_{args.model}_rows.pt")
cmd = [sys.executable, "train.py", "--dataset", args.dataset, "--model", args.model, "--K", str(a["K"]), "--dim", str(a["dim"]),
       "--seed", "0", "--init", f"{best}/s0/best.pt", "--dump_g", out_g, "--dump_train", "1",
       "--out", f"{HERE}/runs_signal/{args.dataset}/{args.model}"]
print(" ".join(cmd), flush=True)
subprocess.run(cmd, cwd=HERE, check=True)
