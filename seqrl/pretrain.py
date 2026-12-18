"""Stage 1: train SASRec from scratch with BCE (1 random negative, original SASRec) or CE (full softmax).

python pretrain.py --dataset Toys --loss ce --seed 0 --out runs/Toys/ce_s0
"""
import argparse
import time

import torch
import torch.nn.functional as F

from core import SeqData, build_model, dump, evaluate, fmt, save_ckpt, set_seed

p = argparse.ArgumentParser()
p.add_argument("--data_root", default="../data/Amazon")
p.add_argument("--dataset", default="Toys")
p.add_argument("--loss", choices=["bce", "ce"], default="ce")
p.add_argument("--dim", type=int, default=64)
p.add_argument("--n_layers", type=int, default=2)
p.add_argument("--n_heads", type=int, default=1)
p.add_argument("--dropout", type=float, default=0.2)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--wd", type=float, default=0.0)
p.add_argument("--batch_size", type=int, default=256)
p.add_argument("--epochs", type=int, default=200)
p.add_argument("--patience", type=int, default=20)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", required=True)
args = p.parse_args()

set_seed(args.seed)
dev = "cuda"
data = SeqData(args.data_root, args.dataset, device=dev)
cfg = dict(dim=args.dim, n_layers=args.n_layers, n_heads=args.n_heads, dropout=args.dropout, max_len=10)
model = build_model(data.n_items, cfg).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
N = data.n_items
print(f"{args.dataset}: items={N} train={len(data.splits['train'][1])} loss={args.loss}", flush=True)

best, best_ep, bad, log = -1, -1, 0, []
for ep in range(args.epochs):
    model.train()
    t0, tot, nb = time.time(), 0.0, 0
    for seq, tgt in data.batches("train", args.batch_size, shuffle=True):
        logits = model(seq)
        if args.loss == "ce":
            loss = F.cross_entropy(logits, tgt)
        else:
            neg = torch.randint(0, N - 1, tgt.shape, device=dev)
            neg = neg + (neg >= tgt).long()  # uniform over items != target
            pos_s = logits.gather(1, tgt[:, None])
            neg_s = logits.gather(1, neg[:, None])
            loss = F.softplus(-pos_s).mean() + F.softplus(neg_s).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        tot += loss.item()
        nb += 1
    m = evaluate(model, data, "valid")
    log.append({"epoch": ep, "loss": tot / nb, **m})
    print(f"ep {ep} loss {tot / nb:.4f} {time.time() - t0:.1f}s | valid {fmt(m)}", flush=True)
    if m["NDCG@10"] > best:
        best, best_ep, bad = m["NDCG@10"], ep, 0
        save_ckpt(f"{args.out}/best.pt", model, cfg, {"epoch": ep})
    else:
        bad += 1
        if bad >= args.patience:
            break

from core import load_ckpt  # noqa: E402

model, _ = load_ckpt(f"{args.out}/best.pt", N, dev)
res = {"args": vars(args), "best_epoch": best_ep,
       "valid": evaluate(model, data, "valid"), "test": evaluate(model, data, "test"), "log": log}
dump(f"{args.out}/result.json", res)
print(f"BEST ep {best_ep}\nvalid {fmt(res['valid'])}\ntest  {fmt(res['test'])}")
