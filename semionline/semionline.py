"""Semi-online SASRec: pretrain on the past, then per quarter update -> score the next quarter.

  init  : SASRec + CE on the rows before --start, early stopping on B0 (cached per dataset and seed)
  loop  : for k = 1..K
            update the model on B_{k-1} for --epochs epochs (no early stopping: the future is unseen);
            reference policy = a frozen copy of the model before this update ("previous model")
            score B_k (full ranking) with the updated model
  methods:
    none : never update (the initial model on every block)
    ce   : CE on the new block
    dpo  : DPO, chosen = target, rejected = a uniform random item
    grpo : GRPO (G items by Gumbel top-k, group-normalized advantage, exact KL to the previous model)
           --reward hit, or a per-row graph signal file signals/<ds>/<name>.pt:
           r = hit + lam * (1 - hit) * g(row, item)
  --replay x adds x * |block| random earlier rows to every update (0 = the new block only).

Per block metrics: HR/NDCG@{5,10,20}, Cov/Tail/ARP@10 (popularity = targets before the block), NDCG@10 of
warm / cold users (interacted before the block or not) and of same-day / later targets.

python semionline.py --dataset Toys --method grpo --reward ppr_prev --lam 0.5 --seed 0 --out runs/Toys/grpo_ppr_prev/x/s0
"""
import argparse
import copy
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from common import HERE, Rows, load_signal, make_blocks
from core import build_model, load_ckpt, save_ckpt, set_seed

p = argparse.ArgumentParser()
p.add_argument("--dataset", default="Toys")
p.add_argument("--start", default="2017Q2")
p.add_argument("--min_rows", type=int, default=1000)
p.add_argument("--method", choices=["none", "ce", "dpo", "grpo"], required=True)
p.add_argument("--epochs", type=int, default=3, help="update epochs per block")
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--batch_size", type=int, default=256)
p.add_argument("--replay", type=float, default=0.0)
p.add_argument("--beta", type=float, default=0.1)
p.add_argument("--G", type=int, default=16)
p.add_argument("--kl", type=float, default=0.1)
p.add_argument("--reward", default="hit", help="hit or a signal name in signals/<ds>/")
p.add_argument("--lam", type=float, default=0.5)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--init_dir", default=os.path.join(HERE, "init"))
p.add_argument("--out", required=True)
args = p.parse_args()

dev = "cuda"
R = Rows(args.dataset, dev)
N = R.N
pre, blocks = make_blocks(R.ts, args.start, args.min_rows)
KS = (5, 10, 20)


# ----------------------------------------------------------------------------- evaluation
@torch.no_grad()
def evaluate(model, rows, t0):
    model.eval()
    pop = R.pop_before(t0)
    tail = torch.ones(N, dtype=torch.bool, device=dev)
    tail[pop.argsort(descending=True)[: int(0.2 * N)]] = False
    ranks, count, arp, tr = [], torch.zeros(N, device=dev), 0.0, 0.0
    for i in range(0, len(rows), 1024):
        b = rows[i:i + 1024]
        top = model(R.seq[b]).topk(max(KS), dim=1).indices
        hit = top == R.tgt[b][:, None]
        ranks.append(torch.where(hit.any(1), hit.float().argmax(1), torch.full_like(b, 10 ** 6)))
        t10 = top[:, :10]
        count += torch.bincount(t10.flatten(), minlength=N).float()
        arp += pop[t10].mean(1).sum().item()
        tr += tail[t10].float().mean(1).sum().item()
    rank = torch.cat(ranks)
    nd = (rank < 10).float() / torch.log2(rank.float() + 2)
    out = {"n": len(rows)}
    for k in KS:
        out[f"HR@{k}"] = (rank < k).float().mean().item()
        out[f"NDCG@{k}"] = ((rank < k).float() / torch.log2(rank.float() + 2)).mean().item()
    out["Cov@10"] = (count > 0).float().mean().item()
    out["ARP@10"] = arp / len(rows)
    out["Tail@10"] = tr / len(rows)
    groups = {"warm": R.warm(rows, t0), "same_day": R.same_day[rows]}
    for g, m in groups.items():
        neg = {"warm": "cold", "same_day": "later"}[g]
        out[f"{g}_frac"] = m.float().mean().item()
        out[f"{g}_NDCG@10"] = nd[m].mean().item() if m.any() else 0.0
        out[f"{neg}_NDCG@10"] = nd[~m].mean().item() if (~m).any() else 0.0
    return out


def fmt(m):
    return " ".join(f"{k}={m[k]:.4f}" for k in ("NDCG@10", "HR@10", "warm_NDCG@10", "cold_NDCG@10", "Tail@10"))


# ----------------------------------------------------------------------------- initial model
def init_model():
    path = os.path.join(args.init_dir, args.dataset, f"s{args.seed}.pt")
    if os.path.exists(path):
        return load_ckpt(path, N, dev)
    set_seed(args.seed)
    cfg = dict(dim=64, n_layers=2, n_heads=1, dropout=0.2, max_len=10)
    model = build_model(N, cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    tr, va = R.idx(pre), R.idx(blocks[0]["mask"])
    best, bad = -1.0, 0
    for ep in range(200):
        model.train()
        perm = tr[torch.randperm(len(tr), device=dev)]
        for i in range(0, len(perm), 256):
            b = perm[i:i + 256]
            loss = F.cross_entropy(model(R.seq[b]), R.tgt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        m = evaluate(model, va, blocks[0]["t0"])
        print(f"init ep {ep} | {blocks[0]['name']} {fmt(m)}", flush=True)
        if m["NDCG@10"] > best:
            best, bad = m["NDCG@10"], 0
            save_ckpt(path + ".tmp", model, cfg, {"epoch": ep, "B0": m})
        else:
            bad += 1
            if bad >= 20:
                break
    os.replace(path + ".tmp", path)
    return load_ckpt(path, N, dev)


os.makedirs(os.path.dirname(os.path.join(args.init_dir, args.dataset, "x")), exist_ok=True)
model, cfg = init_model()
set_seed(args.seed)
sig = None
if args.method == "grpo" and args.reward != "hit":
    sig = load_signal(os.path.join(HERE, "signals", args.dataset, f"{args.reward}.pt"), R.R, dev)


# ----------------------------------------------------------------------------- update steps
def step_ce(b, ref):
    return F.cross_entropy(model(R.seq[b]), R.tgt[b]), {}


def step_dpo(b, ref):
    seq, tgt = R.seq[b], R.tgt[b]
    logp = F.log_softmax(model(seq), -1)
    with torch.no_grad():
        ref_logp = F.log_softmax(ref(seq), -1)
        neg = torch.randint(0, N - 1, (len(b), 1), device=dev)
        neg = neg + (neg >= tgt[:, None]).long()
    r_w = logp.gather(1, tgt[:, None]) - ref_logp.gather(1, tgt[:, None])
    r_l = logp.gather(1, neg) - ref_logp.gather(1, neg)
    return F.softplus(args.beta * (r_l - r_w)).mean(), {}


def reward(b, items):
    hit = (items == R.tgt[b][:, None]).float()
    if sig is None:
        return hit
    ki, kv = sig[0][b], sig[1][b]
    g = ((items[:, :, None] == ki[:, None, :]).float() * kv[:, None, :]).sum(-1)
    return hit + args.lam * (1 - hit) * g


def step_grpo(b, ref):
    seq = R.seq[b]
    logits = model(seq)
    logp = F.log_softmax(logits, -1)
    with torch.no_grad():
        gum = -torch.log(-torch.log(torch.rand_like(logits).clamp_min(1e-20)))
        items = (logits + gum).topk(args.G, dim=1).indices
        r = reward(b, items)
        std = r.std(1, keepdim=True)
        adv = (r - r.mean(1, keepdim=True)) / (std + 1e-4)
        ref_logp = F.log_softmax(ref(seq), -1)
    pg = -(adv * logp.gather(1, items)).mean()
    kl = (logp.exp() * (logp - ref_logp)).sum(1).mean()
    return pg + args.kl * kl, {"reward": r.mean().item(), "nonzero_adv": (std > 0).float().mean().item(), "kl": kl.item()}


STEP = {"ce": step_ce, "dpo": step_dpo, "grpo": step_grpo}


def update(rows, t0):
    ref = copy.deepcopy(model).eval()  # the previous model
    for q in ref.parameters():
        q.requires_grad_(False)
    if args.replay > 0:
        past = R.idx(R.ts < t0)
        rows = torch.cat([rows, past[torch.randint(0, len(past), (int(args.replay * len(rows)),), device=dev)]])
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    stats, nb = {}, 0
    for _ in range(args.epochs):
        model.train()
        perm = rows[torch.randperm(len(rows), device=dev)]
        for i in range(0, len(perm), args.batch_size):
            loss, s = STEP[args.method](perm[i:i + args.batch_size], ref)
            opt.zero_grad()
            loss.backward()
            opt.step()
            nb += 1
            for k, v in s.items():
                stats[k] = stats.get(k, 0.0) + v
    return {k: v / max(nb, 1) for k, v in stats.items()}


# ----------------------------------------------------------------------------- semi-online loop
os.makedirs(args.out, exist_ok=True)
log = []
print(f"{args.dataset}: pre={pre.sum()} rows, blocks " + ", ".join(f"{b['name']}={b['mask'].sum()}" for b in blocks), flush=True)
for k in range(1, len(blocks)):
    t0 = time.time()
    prev, cur = blocks[k - 1], blocks[k]
    s = update(R.idx(prev["mask"]), prev["t0"]) if args.method != "none" else {}
    m = evaluate(model, R.idx(cur["mask"]), cur["t0"])
    log.append({"block": cur["name"], "update_on": prev["name"], **s, **m})
    print(f"{cur['name']} (updated on {prev['name']}, {time.time() - t0:.0f}s) {fmt(m)}", flush=True)
json.dump({"args": vars(args), "blocks": log}, open(os.path.join(args.out, "result.json"), "w"), indent=2)
