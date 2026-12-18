"""Per-row LightGCN signal for the semi-online protocol, one LightGCN per block.

  lgcn_prev : LightGCN trained on the user-item edges with time < B.t0 (the past only)
  lgcn_incl : edges < B.t1, i.e. B's own interactions included (each row's own target edge;
              mirrors the static LightGCN reward of the offline experiment)

Config (layers, reg, lr) and the number of epochs (best epoch of seed 0) come from the offline gnn_rec grid, so no
early stopping on future data is needed. BPR with one uniform negative, as in gnn_rec/train.py.
g(row, i) = exp(s_ui - max_j s_uj) for the user's top-K items; users without an edge before the cut get no signal.
Saved to signals/<ds>/{lgcn_prev,lgcn_incl}.pt.

python lgcn_signal.py --dataset Toys
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from common import HERE, ROOT, Rows, make_blocks
from core import set_seed

import importlib.util

spec = importlib.util.spec_from_file_location("gn_core", os.path.join(ROOT, "gnn_rec", "core.py"))
gn = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gn)

p = argparse.ArgumentParser()
p.add_argument("--dataset", default="Toys")
p.add_argument("--start", default="2017Q2")
p.add_argument("--min_rows", type=int, default=1000)
p.add_argument("--K", type=int, default=100)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()
dev = "cuda"
R = Rows(args.dataset, dev)
_, blocks = make_blocks(R.ts, args.start, args.min_rows)
g = os.path.join(ROOT, "data", "graph", args.dataset)
nU, N = json.load(open(os.path.join(g, "meta.json")))["n_users"], R.N
inter = pd.read_csv(os.path.join(g, "interactions.csv"), usecols=["user", "item", "timestamp"])

confs = glob.glob(os.path.join(ROOT, "gnn_rec", "runs", args.dataset, "lightgcn", "*"))
best = max(confs, key=lambda c: np.mean([json.load(open(f))["valid"]["NDCG@10"] for f in glob.glob(f"{c}/s*/result.json")]))
res = json.load(open(f"{best}/s0/result.json"))
a, epochs = res["args"], max(res["best_epoch"], 1)
print(f"{args.dataset}: LightGCN {os.path.basename(best)} lr={a['lr']} reg={a['reg']} layers={a['n_layers']} epochs={epochs}", flush=True)


def norm_adj(u, i):
    n = nU + N
    row, col = torch.cat([u, i + nU]), torch.cat([i + nU, u])
    deg = torch.bincount(row, minlength=n).float()
    dinv = deg.pow(-0.5)
    dinv[torch.isinf(dinv)] = 0
    return torch.sparse_coo_tensor(torch.stack([row, col]), dinv[row] * dinv[col], (n, n)).coalesce()


def train_lgcn(t_end):
    e = inter[inter["timestamp"] < t_end][["user", "item"]].drop_duplicates()
    eu = torch.tensor(e["user"].to_numpy(), device=dev)
    ei = torch.tensor(e["item"].to_numpy(), device=dev)
    adj = norm_adj(eu, ei)
    set_seed(args.seed)
    model = gn.LightGCN(nU, N, a["dim"], a["n_layers"]).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a["lr"])
    for _ in range(epochs):
        perm = torch.randperm(len(eu), device=dev)
        for s in range(0, len(eu), a["batch_size"]):
            b = perm[s:s + a["batch_size"]]
            u, i = eu[b], ei[b]
            j = torch.randint(0, N, i.shape, device=dev)
            U, I = model.propagate(adj)
            ego = model.emb.weight
            reg = (ego[u].pow(2).sum() + ego[nU + i].pow(2).sum() + ego[nU + j].pow(2).sum()) / 2 / len(b)
            loss = F.softplus((U[u] * I[j]).sum(1) - (U[u] * I[i]).sum(1)).mean() + a["reg"] * reg
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        U, I = model.propagate(adj)
    has = torch.bincount(eu, minlength=nU) > 0
    return U, I, has


out = os.path.join(HERE, "signals", args.dataset)
os.makedirs(out, exist_ok=True)
for name, end in (("lgcn_prev", "t0"), ("lgcn_incl", "t1")):
    idx = torch.full((R.R, args.K), -1, dtype=torch.int32)
    val = torch.zeros(R.R, args.K, dtype=torch.float16)
    for b in blocks:
        U, I, has = train_lgcn(b[end])
        rows = R.idx(b["mask"])
        users = R.user[rows]
        with torch.no_grad():
            sc = U[users] @ I.T
            v, i = torch.exp(sc - sc.max(1, keepdim=True).values).topk(args.K, dim=1)
        i[~has[users]] = -1
        v[~has[users]] = 0
        idx[rows.cpu()] = i.int().cpu()
        val[rows.cpu()] = v.half().cpu()
        hit = (i == R.tgt[rows][:, None]).any(1).float().mean().item()
        print(f"{name} {b['name']}: rows={len(rows)} rows with signal={has[users].float().mean():.3f} "
              f"target in top-{args.K}={hit:.3f}", flush=True)
    torch.save({"idx": idx, "val": val, "start": args.start, "min_rows": args.min_rows}, os.path.join(out, f"{name}.pt"))
