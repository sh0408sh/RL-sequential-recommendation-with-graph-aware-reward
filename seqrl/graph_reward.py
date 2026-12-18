"""Precompute graph signals for graph-reward GRPO and its non-RL controls. Train graph only (no leakage).

  ppr  : for every item t, the top-K items by personalized PageRank from t on the undirected item-item
         transition graph (data/graph/<ds>/ii_train.csv, edge weight = transition count), self excluded.
  lgcn : for every user u, the top-K items by the best LightGCN (gnn_rec, chosen on valid, seed 0),
         propagated on the train graph. Users without a train edge get an empty (all-zero) row.

Each table is (idx [rows, K], val [rows, K]) with val in [0, 1] and the row max = 1, so it can be used
directly as a graded reward g(key, item). Saved to graph_cache/<ds>/{ppr,lgcn}_top<K>.pt

python graph_reward.py --dataset Toys
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

p = argparse.ArgumentParser()
p.add_argument("--dataset", default="Toys")
p.add_argument("--K", type=int, default=100)
p.add_argument("--alpha", type=float, default=0.15, help="PPR restart probability")
p.add_argument("--graph_root", default="../data/graph")
p.add_argument("--gnn_root", default="../gnn_rec")
p.add_argument("--out", default="graph_cache")
args = p.parse_args()
dev = "cuda"
out = os.path.join(args.out, args.dataset)
os.makedirs(out, exist_ok=True)
meta = json.load(open(os.path.join(args.graph_root, args.dataset, "meta.json")))
N = meta["n_items"]


def topk_rows(scores, K):
    v, i = scores.topk(K, dim=1)
    v = v.clamp(min=0)
    v = v / v[:, :1].clamp(min=1e-12)  # row max = 1 (rows of zeros stay zero)
    return i.cpu(), v.cpu()


# ---------------------------------------------------------------- PPR on the item-item graph
ii = pd.read_csv(os.path.join(args.graph_root, args.dataset, "ii_train.csv"))
W = torch.zeros(N, N, device=dev)
s, d, c = (torch.tensor(ii[k].to_numpy(), device=dev) for k in ["src", "dst", "count"])
W.index_put_((s, d), c.float(), accumulate=True)
W = W + W.T  # undirected
deg = W.sum(1, keepdim=True)
P = W / deg.clamp(min=1e-12)  # row-stochastic random walk (isolated items: zero row)
ppr = args.alpha * torch.linalg.inv(torch.eye(N, device=dev) - (1 - args.alpha) * P)
ppr.fill_diagonal_(0)
idx, val = topk_rows(ppr, args.K)
iso = (deg.squeeze(1) == 0).float().mean().item()
torch.save({"idx": idx, "val": val, "isolated_items": iso}, os.path.join(out, f"ppr_top{args.K}.pt"))
print(f"ppr: items={N} isolated={iso:.3f} | mean val at rank 1/10/50/100: "
      f"{val[:, 0].mean():.3f} {val[:, 9].mean():.3f} {val[:, 49].mean():.3f} {val[:, -1].mean():.3f}")
del W, P, ppr

# ---------------------------------------------------------------- LightGCN user -> item scores
sys.path.insert(0, os.path.abspath(args.gnn_root))
from core import GraphData, build_model  # noqa: E402  (gnn_rec/core.py)

confs = glob.glob(os.path.join(args.gnn_root, "runs", args.dataset, "lightgcn", "*"))
best = max(confs, key=lambda c: np.mean([json.load(open(f))["valid"]["NDCG@10"]
                                         for f in glob.glob(f"{c}/s*/result.json")]))
ck = torch.load(os.path.join(best, "s0", "best.pt"), map_location=dev)
data = GraphData(args.dataset, dev)
model = build_model("lightgcn", data, ck["cfg"]).to(dev)
model.load_state_dict(ck["state_dict"])
model.eval()
with torch.no_grad():
    U, I = model.propagate(data.adj["train"])
    has_edge = torch.bincount(data.edges["train"][0], minlength=data.n_users) > 0
    idx_l, val_l = [], []
    for s0 in range(0, data.n_users, 4096):
        sc = U[s0:s0 + 4096] @ I.T
        sc = torch.exp(sc - sc.max(1, keepdim=True).values)  # softmax ratio to the user's top item
        sc[~has_edge[s0:s0 + 4096]] = 0
        i_, v_ = topk_rows(sc, args.K)
        idx_l.append(i_)
        val_l.append(v_)
idx, val = torch.cat(idx_l), torch.cat(val_l)
torch.save({"idx": idx, "val": val, "source": best, "cold_users": (~has_edge).float().mean().item()},
           os.path.join(out, f"lgcn_top{args.K}.pt"))
print(f"lgcn: {os.path.relpath(best, args.gnn_root)} users={data.n_users} cold={(~has_edge).float().mean():.3f} | "
      f"mean val at rank 1/10/50/100: {val[:, 0].mean():.3f} {val[:, 9].mean():.3f} {val[:, 49].mean():.3f} {val[:, -1].mean():.3f}")
