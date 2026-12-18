"""Per-row PPR signal for the semi-online protocol, built per block from the item-item transition graph.

  ppr_prev : rows of block B use the graph of transitions (last history item -> target) with target time
             < B.t0, i.e. only the past (time-consistent at block granularity)
  ppr_incl : the graph also contains B's own transitions (< B.t1), including each row's own target edge.
             This mirrors the static graph reward of the offline experiment (future + own-target leakage)

g(row, i) = PPR(target -> i) / max, top-K, as in seqrl/graph_reward.py. Rows outside the blocks get no signal.
Saved to signals/<ds>/{ppr_prev,ppr_incl}.pt with idx [R, K] (int32, -1 = none) and val [R, K] (fp16).

python ppr_signal.py --dataset Toys
"""
import argparse
import os

import torch

from common import HERE, Rows, make_blocks

p = argparse.ArgumentParser()
p.add_argument("--dataset", default="Toys")
p.add_argument("--start", default="2017Q2")
p.add_argument("--min_rows", type=int, default=1000)
p.add_argument("--K", type=int, default=100)
p.add_argument("--alpha", type=float, default=0.15)
args = p.parse_args()
dev = "cuda"
R = Rows(args.dataset, dev)
N = R.N
_, blocks = make_blocks(R.ts, args.start, args.min_rows)
last = R.seq[:, -1]  # left padded: the most recent history item
ts = torch.tensor(R.ts, device=dev)


def ppr_topk(t_end):
    m = ts < t_end
    W = torch.zeros(N, N, device=dev)
    W.index_put_((last[m], R.tgt[m]), torch.ones(int(m.sum()), device=dev), accumulate=True)
    W = W + W.T
    deg = W.sum(1, keepdim=True)
    P = W / deg.clamp(min=1e-12)
    ppr = args.alpha * torch.linalg.inv(torch.eye(N, device=dev) - (1 - args.alpha) * P)
    ppr.fill_diagonal_(0)
    v, i = ppr.topk(args.K, dim=1)
    v = v.clamp(min=0)
    v = v / v[:, :1].clamp(min=1e-12)
    i[v == 0] = -1
    return i, v, (deg.squeeze(1) == 0).float().mean().item()


out = os.path.join(HERE, "signals", args.dataset)
os.makedirs(out, exist_ok=True)
for name, end in (("ppr_prev", "t0"), ("ppr_incl", "t1")):
    idx = torch.full((R.R, args.K), -1, dtype=torch.int32)
    val = torch.zeros(R.R, args.K, dtype=torch.float16)
    for b in blocks:
        i, v, iso = ppr_topk(b[end])
        rows = R.idx(b["mask"])
        key = R.tgt[rows]
        idx[rows.cpu()] = i[key].int().cpu()
        val[rows.cpu()] = v[key].half().cpu()
        cover = (i[key] >= 0).any(1).float().mean().item()
        print(f"{name} {b['name']}: rows={len(rows)} isolated items={iso:.3f} rows with signal={cover:.3f}", flush=True)
    torch.save({"idx": idx, "val": val, "start": args.start, "min_rows": args.min_rows}, os.path.join(out, f"{name}.pt"))
