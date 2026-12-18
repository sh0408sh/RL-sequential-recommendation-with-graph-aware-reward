"""Stage 2: start from a pretrained SASRec checkpoint and fine-tune it with one method.

  ce    : keep training with CE for the same budget (controls for "just more training")
  dpo   : (S-)DPO, chosen = target, rejected = neg_num items (random or hard from the reference top-K)
  grpo  : GRPO-style policy gradient. Per state, G items are drawn from the policy
          (sampling without replacement, or deterministic top-G like ReRe's beam search),
          rewarded, and normalized inside the group. Exact KL(pi || pi_ref) over all items.

The frozen copy of the starting checkpoint is the reference policy for dpo / grpo.

python finetune.py --init runs/Toys/ce_s0/best.pt --method grpo --reward hit --out runs/Toys/grpo_hit_s0
"""
import argparse
import copy
import time

import torch
import torch.nn.functional as F

from core import SeqData, dump, evaluate, fmt, load_ckpt, save_ckpt, set_seed

p = argparse.ArgumentParser()
p.add_argument("--data_root", default="../data/Amazon")
p.add_argument("--dataset", default="Toys")
p.add_argument("--init", required=True)
p.add_argument("--method", choices=["ce", "ce_graph", "dpo", "grpo"], required=True)
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--batch_size", type=int, default=256)
p.add_argument("--epochs", type=int, default=20)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", required=True)
# dpo
p.add_argument("--beta", type=float, default=0.1, help="DPO temperature")
p.add_argument("--neg_num", type=int, default=1, help="1 = DPO, >1 = S-DPO")
p.add_argument("--neg_type", choices=["random", "hard"], default="random")
p.add_argument("--hard_k", type=int, default=50, help="hard negatives come from the reference top-K")
# grpo
p.add_argument("--G", type=int, default=16)
p.add_argument("--sample", choices=["sample", "topk"], default="sample")
p.add_argument("--temp", type=float, default=1.0)
p.add_argument("--reward", choices=["hit", "rank", "sim", "ppr", "lgcn", "signal"], default="hit")
p.add_argument("--signal", default="", help="--reward signal: per-row g file (idx / val [R, K], rows = train + valid + test)")
p.add_argument("--kl", type=float, default=1e-3, help="coefficient of exact KL(pi || pi_ref)")
# graph signals (graph_reward.py): reward = hit + lam * (1 - hit) * g(key, item), g in [0, 1]
#   ppr : key = target item, g = PPR from the target on the train item-item graph
#   lgcn: key = user,        g = LightGCN preference of the user on the train user-item graph
p.add_argument("--lam", type=float, default=0.5)
p.add_argument("--graph", choices=["ppr", "lgcn"], default="ppr", help="graph signal for --method ce_graph")
p.add_argument("--eps", type=float, default=0.1, help="ce_graph: target = (1-eps) onehot + eps * graph dist")
p.add_argument("--graph_cache", default="graph_cache")
args = p.parse_args()

set_seed(args.seed)
dev = "cuda"
data = SeqData(args.data_root, args.dataset, device=dev)
N = data.n_items
model, cfg = load_ckpt(args.init, N, dev)
ref = copy.deepcopy(model).eval()
for q in ref.parameters():
    q.requires_grad_(False)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

# ReRe ranking penalty: the i-th ranked wrong item in a group that contains the target
# gets -w_i, with w_i = 1/log2(i+2) normalized to sum 1 over the G positions.
w = 1.0 / torch.log2(torch.arange(args.G, device=dev).float() + 2)
rank_pen = w / w.sum()
with torch.no_grad():
    ref_emb = F.normalize(ref.item_emb.weight[:N], dim=-1)


GRAPH = {}


def graph_table(name):
    if name not in GRAPH:
        t = torch.load(f"{args.graph_cache}/{args.dataset}/{name}_top100.pt")
        GRAPH[name] = (t["idx"].to(dev), t["val"].to(dev))
    return GRAPH[name]


def graph_key(name, tgt, user):
    return tgt if name == "ppr" else user


def graded(name, key, items):
    """g(key, item) in [0, 1] for items (B, G): the item's value in the key's top-K list, else 0."""
    idx, val = graph_table(name)
    ki, kv = idx[key], val[key]  # (B, K)
    return ((items[:, :, None] == ki[:, None, :]).float() * kv[:, None, :]).sum(-1)


def graph_dist(name, key):
    """The key's top-K list as a distribution over all items, (B, N); all-zero rows stay zero."""
    idx, val = graph_table(name)
    q = torch.zeros(len(key), N, device=dev).scatter_(1, idx[key], val[key])
    return q / q.sum(1, keepdim=True).clamp(min=1e-12)


def reward_fn(items, logp_items, tgt, user=None):
    """items: (B, G) sampled ids, logp_items: their log-probs under the policy, tgt: (B,)."""
    hit = (items == tgt[:, None]).float()
    if args.reward == "hit":
        return hit
    if args.reward in ("ppr", "lgcn"):
        g = graded(args.reward, graph_key(args.reward, tgt, user), items)
        return hit + args.lam * (1 - hit) * g
    if args.reward == "signal":
        # per-row signal (e.g. a temporal graph model's g_t): rows of the batch are in ROWS
        ki, kv = SIG[0][ROWS], SIG[1][ROWS]
        g = ((items[:, :, None] == ki[:, None, :]).float() * kv[:, None, :]).sum(-1)
        return hit + args.lam * (1 - hit) * g
    if args.reward == "rank":
        # position of each item when the group is ordered by policy probability
        pos = logp_items.argsort(1, descending=True).argsort(1)
        has_hit = hit.any(1, keepdim=True).float()
        return hit - has_hit * (1 - hit) * rank_pen[pos]
    # sim: dense reward, cosine between the item and the target in the frozen reference embedding space
    sim = (ref_emb[items] * ref_emb[tgt][:, None]).sum(-1).clamp(min=0)
    return torch.maximum(hit, sim)


def step_ce(seq, tgt, user):
    return F.cross_entropy(model(seq), tgt), {}


def step_ce_graph(seq, tgt, user):
    """Non-RL control: the same graph signal used as soft labels (graph label smoothing / distillation)."""
    logp = F.log_softmax(model(seq), -1)
    q = graph_dist(args.graph, graph_key(args.graph, tgt, user))
    has = (q.sum(1) > 0).float()  # rows without a graph list fall back to plain CE
    ce = -logp.gather(1, tgt[:, None]).squeeze(1)
    soft = -(q * logp).sum(1)
    loss = ((1 - args.eps * has) * ce + args.eps * has * soft).mean()
    return loss, {"graph_rows": has.mean().item()}


def step_dpo(seq, tgt, user):
    B, k = len(tgt), args.neg_num
    logp = F.log_softmax(model(seq), -1)
    with torch.no_grad():
        ref_logits = ref(seq)
        ref_logp = F.log_softmax(ref_logits, -1)
        if args.neg_type == "random":
            neg = torch.randint(0, N - 1, (B, k), device=dev)
            neg = neg + (neg >= tgt[:, None]).long()
        else:
            cand = ref_logits.topk(args.hard_k + 1, dim=1).indices
            cand_ok = cand != tgt[:, None]
            # pick k of the top-K candidates that are not the target, uniformly
            score = torch.rand(cand.shape, device=dev) - (~cand_ok).float() * 10
            neg = cand.gather(1, score.topk(k, dim=1).indices)
    r_w = logp.gather(1, tgt[:, None]) - ref_logp.gather(1, tgt[:, None])  # (B,1)
    r_l = logp.gather(1, neg) - ref_logp.gather(1, neg)  # (B,k)
    margin = args.beta * (r_l - r_w)  # loss = -log sigmoid(-logsumexp(margin)) (S-DPO)
    loss = F.softplus(torch.logsumexp(margin, 1)).mean()
    acc = (r_w > r_l.max(1, keepdim=True).values).float().mean().item()
    return loss, {"pref_acc": acc, "r_w": r_w.mean().item(), "r_l": r_l.mean().item()}


def step_grpo(seq, tgt, user):
    logits = model(seq)
    logp = F.log_softmax(logits, -1)
    with torch.no_grad():
        if args.sample == "topk":
            items = logits.topk(args.G, dim=1).indices
        else:  # Gumbel top-k = sampling G distinct items from softmax(logits / temp)
            g = -torch.log(-torch.log(torch.rand_like(logits).clamp_min(1e-20)))
            items = (logits / args.temp + g).topk(args.G, dim=1).indices
    lp = logp.gather(1, items)
    with torch.no_grad():
        r = reward_fn(items, lp, tgt, user)
        std = r.std(1, keepdim=True)
        adv = (r - r.mean(1, keepdim=True)) / (std + 1e-4)
        ref_logp = F.log_softmax(ref(seq), -1)
    pg = -(adv * lp).mean()
    kl = (logp.exp() * (logp - ref_logp)).sum(1).mean()
    loss = pg + args.kl * kl
    return loss, {"reward": r.mean().item(), "hit_in_group": (items == tgt[:, None]).any(1).float().mean().item(),
                  "nonzero_adv": (std.squeeze(1) > 0).float().mean().item(), "kl": kl.item()}


SIG, ROWS = None, None
if args.reward == "signal":
    _s = torch.load(args.signal, map_location=dev)
    SIG = (_s["idx"].long(), _s["val"].float())
    assert len(SIG[0]) == sum(len(data.splits[s][1]) for s in ("train", "valid", "test")), "signal rows != data rows"
    print(f"signal {args.signal}: train rows with g = {(SIG[0][:len(data.splits['train'][1])] >= 0).any(1).float().mean():.3f}", flush=True)

step = {"ce": step_ce, "ce_graph": step_ce_graph, "dpo": step_dpo, "grpo": step_grpo}[args.method]

init_valid = evaluate(model, data, "valid")
print(f"init valid {fmt(init_valid)}", flush=True)
best, best_ep, log = init_valid["NDCG@10"], -1, []
save_ckpt(f"{args.out}/best.pt", model, cfg, {"epoch": -1})
for ep in range(args.epochs):
    model.train()
    t0, tot, nb, stats = time.time(), 0.0, 0, {}
    for seq, tgt, user, ROWS in data.batches("train", args.batch_size, shuffle=True, with_user=True, with_idx=True):
        loss, s = step(seq, tgt, user)
        opt.zero_grad()
        loss.backward()
        opt.step()
        tot += loss.item()
        nb += 1
        for k, v in s.items():
            stats[k] = stats.get(k, 0.0) + v
    stats = {k: v / nb for k, v in stats.items()}
    m = evaluate(model, data, "valid")
    log.append({"epoch": ep, "loss": tot / nb, **stats, **m})
    extra = " ".join(f"{k}={v:.4f}" for k, v in stats.items())
    print(f"ep {ep} loss {tot / nb:.4f} {extra} {time.time() - t0:.1f}s | valid {fmt(m)}", flush=True)
    if m["NDCG@10"] > best:
        best, best_ep = m["NDCG@10"], ep
        save_ckpt(f"{args.out}/best.pt", model, cfg, {"epoch": ep})

model, _ = load_ckpt(f"{args.out}/best.pt", N, dev)
res = {"args": vars(args), "best_epoch": best_ep, "init_valid": init_valid,
       "valid": evaluate(model, data, "valid"), "test": evaluate(model, data, "test"), "log": log}
dump(f"{args.out}/result.json", res)
print(f"BEST ep {best_ep} (-1 = init)\nvalid {fmt(res['valid'])}\ntest  {fmt(res['test'])}")
