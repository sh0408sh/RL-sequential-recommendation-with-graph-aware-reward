"""Train LightGCN or NGCF with BPR (1 uniform negative per positive edge) on the train graph.

Model selection: best valid NDCG@10 (unmasked, same as seqrl), checked every --eval_every epochs.
Test: the selected parameters, propagated on the train+valid graph (and, for reference, on the train graph).

python train.py --model lightgcn --dataset Toys --n_layers 3 --reg 1e-4 --seed 0 --out runs/Toys/lightgcn/...
"""
import argparse
import json
import os
import time

import torch
import torch.nn.functional as F

from core import GraphData, build_model, evaluate, fmt, set_seed

p = argparse.ArgumentParser()
p.add_argument("--model", choices=["lightgcn", "ngcf"], required=True)
p.add_argument("--dataset", default="Toys")
p.add_argument("--dim", type=int, default=64)
p.add_argument("--n_layers", type=int, default=3)
p.add_argument("--dropout", type=float, default=0.1, help="NGCF message dropout")
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--reg", type=float, default=1e-4, help="L2 on the ego embeddings of the batch")
p.add_argument("--batch_size", type=int, default=2048)
p.add_argument("--epochs", type=int, default=500)
p.add_argument("--eval_every", type=int, default=5)
p.add_argument("--patience", type=int, default=10, help="in evaluations")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", required=True)
args = p.parse_args()

set_seed(args.seed)
dev = "cuda"
data = GraphData(args.dataset, dev)
cfg = dict(dim=args.dim, n_layers=args.n_layers, dropout=args.dropout)
model = build_model(args.model, data, cfg).to(dev)
opt = torch.optim.Adam(model.parameters(), lr=args.lr)
adj = data.adj["train"]
eu, ei = data.edges["train"]
nU = data.n_users
print(f"{args.dataset} {args.model} users={nU} items={data.n_items} train_edges={len(eu)} "
      f"cold_valid_users={data.cold_valid:.3f}", flush=True)

os.makedirs(args.out, exist_ok=True)
best, best_ep, bad, log = -1.0, -1, 0, []
for ep in range(1, args.epochs + 1):
    model.train()
    t0, tot = time.time(), 0.0
    perm = torch.randperm(len(eu), device=dev)
    for s in range(0, len(eu), args.batch_size):
        b = perm[s:s + args.batch_size]
        u, i = eu[b], ei[b]
        j = torch.randint(0, data.n_items, i.shape, device=dev)  # uniform negative (collisions are rare)
        U, I = model.propagate(adj)
        pos = (U[u] * I[i]).sum(1)
        neg = (U[u] * I[j]).sum(1)
        ego = model.emb.weight
        reg = (ego[u].pow(2).sum() + ego[nU + i].pow(2).sum() + ego[nU + j].pow(2).sum()) / 2 / len(b)
        loss = F.softplus(neg - pos).mean() + args.reg * reg
        opt.zero_grad()
        loss.backward()
        opt.step()
        tot += loss.item()
    if ep % args.eval_every:
        continue
    m = evaluate(model, data, "valid", "train")
    log.append({"epoch": ep, "loss": tot, **m})
    print(f"ep {ep} loss {tot:.3f} {time.time() - t0:.1f}s | valid {fmt(m)}", flush=True)
    if m["NDCG@10"] > best:
        best, best_ep, bad = m["NDCG@10"], ep, 0
        torch.save({"state_dict": model.state_dict(), "cfg": cfg, "args": vars(args)}, f"{args.out}/best.pt")
    else:
        bad += 1
        if bad >= args.patience:
            break

model.load_state_dict(torch.load(f"{args.out}/best.pt")["state_dict"])
res = {"args": vars(args), "best_epoch": best_ep, "cold_valid_users": data.cold_valid,
       "valid": evaluate(model, data, "valid", "train")}
if "test" in data.eval:
    res["test"] = evaluate(model, data, "test", "trainval")
    res["test_traingraph"] = evaluate(model, data, "test", "train")
res["log"] = log
json.dump(res, open(f"{args.out}/result.json", "w"), indent=2)
print(f"BEST ep {best_ep}\nvalid {fmt(res['valid'])}")
if "test" in res:
    print(f"test  {fmt(res['test'])}\ntest(train graph) {fmt(res['test_traingraph'])}")
