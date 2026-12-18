"""Train / evaluate a temporal graph recommender on the interaction stream.

Protocol (same rows and metrics as seqrl / gnn_rec):
  * the stream is processed in chronological batches; for each batch the model first predicts its target
    edges from the state built by all earlier batches, then the batch is added to the state
  * loss = sampled softmax CE (targets + 1024 uniform items per batch) on the train target edges (the rows
    SASRec trains on); evaluation always ranks all items
  * every epoch: reset the state, stream the train part (training), then stream the valid part (no grad)
    and score its targets -> early stopping on valid NDCG@10
  * final: best weights, reset, replay train, then score valid and test while streaming on; the state keeps
    absorbing valid / test edges after predicting them (like SASRec seeing them in later histories)

python train.py --dataset Toys --model tgn --out runs/Toys/tgn/test/s0
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from data import Metrics, Stream
from models import MODELS, State

p = argparse.ArgumentParser()
p.add_argument("--dataset", default="Toys")
p.add_argument("--model", choices=list(MODELS), default="tgn")
p.add_argument("--dim", type=int, default=64)
p.add_argument("--K", type=int, default=10, help="recent neighbors kept per node")
p.add_argument("--dropout", type=float, default=0.1)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--bs", type=int, default=200)
p.add_argument("--epochs", type=int, default=50)
p.add_argument("--patience", type=int, default=5)
p.add_argument("--user_static", type=int, default=0, help="1 = learnable static user embeddings (transductive)")
p.add_argument("--wd", type=float, default=0.0)
p.add_argument("--n_neg", type=int, default=1024, help="sampled softmax negatives in training (0 = all items)")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", required=True)
p.add_argument("--cut", default="", help="t0,t1 unix seconds: train < t0 <= valid < t1 <= test (semi-online)")
p.add_argument("--dump_g", default="", help="save the per-row top-K signal of every valid/test target here")
p.add_argument("--g_k", type=int, default=100)
p.add_argument("--dump_train", type=int, default=0, help="1 = also score the train targets (offline reward signal)")
p.add_argument("--init", default="", help="load these weights and skip training (e.g. a finished run's best.pt)")
args = p.parse_args()

random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
dev = "cuda"
S = Stream(args.dataset, dev, tuple(int(x) for x in args.cut.split(",")) if args.cut else None)
U, N = S.U, S.N
model = MODELS[args.model](U + N, args.dim, args.K, args.dropout).to(dev)
model.U, model.user_static = U, bool(args.user_static)
opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
st = State(U + N, args.dim, args.K, dev)
items = torch.arange(U, U + N, device=dev)


def stream(split, mode, metrics=None, pending=None, collect=None):
    """mode: train (loss on targets), eval (score targets into metrics), replay (state only).
    collect: list that receives (row ids, top-K items, top-K scores) of every scored target."""
    model.train(mode == "train")
    tot, nb = 0.0, 0
    for i, j in S.bounds(split, args.bs):
        src, dst, t, e, tgt = S.src[i:j], S.dst[i:j], S.t[i:j], S.e[i:j], S.target[i:j]
        with torch.set_grad_enabled(mode == "train"):
            mem, last = st.mem, st.last_t
            upd = None
            if pending is not None:
                st.push(*pending)
                upd = model.mem_update(st, *pending)
                if upd is not None:
                    mem = st.mem.index_put((upd[0],), upd[1])
                    last = st.last_t.index_put((upd[0],), upd[2])
            if mode != "replay" and tgt.any():
                u, t_q = src[tgt], t[tgt]
                zu = model.embed(st, mem, last, u, t_q, True)
                if mode == "train" and 0 < args.n_neg < N:
                    # sampled softmax: the batch's targets + n_neg uniform items (shared by the batch)
                    cand, inv = torch.unique(torch.cat([dst[tgt] - U, torch.randint(0, N, (args.n_neg,), device=dev)]),
                                             return_inverse=True)
                    label = inv[: len(u)]
                else:
                    cand, label = items - U, dst[tgt] - U
                zi = model.embed(st, mem, last, cand + U, t[:1].expand(len(cand)), False)
                scores = zu @ zi.T
                if mode == "train":
                    loss = F.cross_entropy(scores, label)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    tot, nb = tot + loss.item(), nb + 1
                else:
                    metrics.add(scores.detach(), dst[tgt] - U, S.warm[u])
                    if collect is not None:
                        v, k = scores.topk(args.g_k, dim=1)
                        collect.append((S.row[i:j][tgt], k, v))
        if upd is not None:
            st.mem[upd[0]] = upd[1].detach()
            st.last_t[upd[0]] = upd[2].detach()
        pending = (src, dst, t, e)
    return pending, tot / max(nb, 1)


def fmt(m):
    return " ".join(f"{k}={v:.4f}" for k, v in m.items() if k in ("HR@10", "NDCG@10", "Cov@10", "Tail@10", "warm_NDCG@10", "cold_NDCG@10"))


os.makedirs(args.out, exist_ok=True)
best, best_ep, bad, log = -1.0, -1, 0, []
if args.init:
    torch.save(torch.load(args.init), f"{args.out}/best.pt")
for ep in range(0 if args.init else args.epochs):
    t0 = time.time()
    st.reset()
    pending, loss = stream("train", "train")
    mv = Metrics(S.pop)
    with torch.no_grad():
        stream("valid", "eval", mv, pending)
    m = mv.result()
    log.append({"epoch": ep, "loss": loss, **m})
    print(f"ep {ep} loss {loss:.4f} {time.time() - t0:.1f}s | valid {fmt(m)}", flush=True)
    if m["NDCG@10"] > best:
        best, best_ep, bad = m["NDCG@10"], ep, 0
        torch.save(model.state_dict(), f"{args.out}/best.pt")
    else:
        bad += 1
        if bad >= args.patience:
            break

model.load_state_dict(torch.load(f"{args.out}/best.pt"))
st.reset()
mv, mt = Metrics(S.pop), Metrics(S.pop)
with torch.no_grad():
    col = [] if args.dump_g else None
    if args.dump_g and args.dump_train:
        # train targets scored from the state of all earlier edges (the weights did see these targets in training)
        pending, _ = stream("train", "eval", Metrics(S.pop), None, col)
    else:
        pending, _ = stream("train", "replay")
    pending, _ = stream("valid", "eval", mv, pending, col)
    stream("test", "eval", mt, pending, col)
if args.dump_g:
    # g(row, i) = softmax ratio to the row's top item, as for the LightGCN signal: exp(s_i - max_j s_j)
    idx = torch.full((S.R, args.g_k), -1, dtype=torch.int32)
    val = torch.zeros(S.R, args.g_k, dtype=torch.float16)
    for r, k, v in col:
        idx[r.cpu()] = k.int().cpu()
        val[r.cpu()] = torch.exp(v - v[:, :1]).half().cpu()
    os.makedirs(os.path.dirname(os.path.abspath(args.dump_g)), exist_ok=True)
    torch.save({"idx": idx, "val": val, "model": args.model, "cut": args.cut}, args.dump_g)
    print(f"dumped g for {sum(len(r) for r, _, _ in col)} rows -> {args.dump_g}")
res = {"args": vars(args), "best_epoch": best_ep, "valid": mv.result(), "test": mt.result(), "log": log}
json.dump(res, open(f"{args.out}/result.json", "w"), indent=2)
print(f"BEST ep {best_ep}\nvalid {fmt(res['valid'])}\ntest  {fmt(res['test'])}")
