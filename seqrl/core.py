"""Shared pieces for SASRec + preference optimization / RL experiments.

Data: the ReRe Amazon csv files. Each row is one (history -> next item) example;
histories hold at most 10 item ids and train already contains every prefix of a
user sequence, so the model only predicts at the last position.
Item ids are 0..N-1, N is the padding id. Sequences are left padded so the last
position is always the most recent item.
"""
import ast
import json
import math
import os
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

AMAZON = {
    "Industrial": "Industrial_and_Scientific_5_1996-10-2018-11",
    "Office": "Office_Products_5_2016-10-2018-11",
    "Toys": "Toys_and_Games_5_2016-10-2018-11",
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ----------------------------------------------------------------------------- data
class SeqData:
    def __init__(self, data_root, dataset, max_len=10, device="cuda"):
        name = AMAZON.get(dataset, dataset)
        with open(os.path.join(data_root, "info", f"{name}.txt")) as f:
            self.n_items = sum(1 for _ in f)
        self.max_len = max_len
        self.device = device
        self.splits = {}
        self.users = {}  # row -> user index of data/graph/<dataset>/users.csv (for graph rewards)
        users_csv = os.path.join(os.path.dirname(os.path.abspath(data_root)), "graph", dataset, "users.csv")
        uid = None
        if os.path.exists(users_csv):
            u = pd.read_csv(users_csv)
            uid = dict(zip(u["raw_user_id"], u["user"]))
        for split in ["train", "valid", "test"]:
            df = pd.read_csv(os.path.join(data_root, split, f"{name}.csv"))
            if uid is not None:
                self.users[split] = torch.tensor(df["user_id"].map(uid).to_numpy(), device=device)
            hist = [ast.literal_eval(h)[-max_len:] for h in df["history_item_id"]]
            seq = np.full((len(df), max_len), self.n_items, dtype=np.int64)
            for i, h in enumerate(hist):
                seq[i, max_len - len(h):] = h
            self.splits[split] = (
                torch.from_numpy(seq).to(device),
                torch.from_numpy(df["item_id"].to_numpy(dtype=np.int64)).to(device),
            )
        # popularity = how often an item is a training target
        _, tgt = self.splits["train"]
        self.pop = torch.bincount(tgt, minlength=self.n_items).float()

    def batches(self, split, batch_size, shuffle=False, with_user=False, with_idx=False):
        """with_idx also yields the row indices inside the split (train rows = global row ids 0..)"""
        seq, tgt = self.splits[split]
        idx = torch.randperm(len(tgt), device=self.device) if shuffle else torch.arange(len(tgt), device=self.device)
        for i in range(0, len(tgt), batch_size):
            b = idx[i:i + batch_size]
            out = (seq[b], tgt[b]) + ((self.users[split][b],) if with_user else ()) + ((b,) if with_idx else ())
            yield out


# ----------------------------------------------------------------------------- model
class SASRec(nn.Module):
    """Pre-LN causal transformer, item embeddings tied with the output layer."""

    def __init__(self, n_items, max_len=10, dim=64, n_layers=2, n_heads=1, dropout=0.2):
        super().__init__()
        self.n_items, self.n_heads = n_items, n_heads
        self.item_emb = nn.Embedding(n_items + 1, dim, padding_idx=n_items)
        self.pos_emb = nn.Embedding(max_len, dim)
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(dim, n_heads, dim * 4, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.ln = nn.LayerNorm(dim)
        nn.init.normal_(self.item_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)

    def state(self, seq):
        B, L = seq.shape
        pad = seq == self.n_items
        x = self.item_emb(seq) * math.sqrt(self.item_emb.embedding_dim)
        x = self.drop(x + self.pos_emb.weight[None, :L])
        causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=seq.device), 1)
        mask = causal[None] | pad[:, None, :]  # True = blocked
        eye = torch.eye(L, dtype=torch.bool, device=seq.device)[None]
        mask = mask & ~eye  # every position can see itself, so no row is fully masked
        mask = mask.repeat_interleave(self.n_heads, 0)
        h = self.encoder(x, mask=mask)
        return self.ln(h[:, -1])

    def forward(self, seq):
        """Logits over all items, shape (B, N)."""
        return self.state(seq) @ self.item_emb.weight[: self.n_items].T


def build_model(n_items, cfg):
    return SASRec(n_items, cfg.get("max_len", 10), cfg.get("dim", 64), cfg.get("n_layers", 2),
                  cfg.get("n_heads", 1), cfg.get("dropout", 0.2))


def save_ckpt(path, model, cfg, extra=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "cfg": cfg, "extra": extra or {}}, path)


def load_ckpt(path, n_items, device):
    ck = torch.load(path, map_location=device)
    model = build_model(n_items, ck["cfg"]).to(device)
    model.load_state_dict(ck["state_dict"])
    return model, ck["cfg"]


# ----------------------------------------------------------------------------- eval
KS = (5, 10, 20)


@torch.no_grad()
def evaluate(model, data, split, batch_size=1024):
    """Full ranking over all items. Accuracy plus beyond-accuracy metrics on the top-10."""
    model.eval()
    N = data.n_items
    pop = data.pop
    # long tail = the 80% least popular items (by training-target count)
    order = torch.argsort(pop, descending=True)
    tail = torch.ones(N, dtype=torch.bool, device=pop.device)
    tail[order[: int(0.2 * N)]] = False

    hr = {k: 0.0 for k in KS}
    ndcg = {k: 0.0 for k in KS}
    rec_count = torch.zeros(N, device=pop.device)
    arp, tail_ratio, n = 0.0, 0.0, 0
    for seq, tgt in data.batches(split, batch_size):
        logits = model(seq)
        top = logits.topk(max(KS), dim=1).indices
        hit = top == tgt[:, None]
        rank = torch.where(hit.any(1), hit.float().argmax(1), torch.full_like(tgt, 10 ** 6))
        for k in KS:
            h = rank < k
            hr[k] += h.sum().item()
            ndcg[k] += (h.float() / torch.log2(rank.float() + 2)).sum().item()
        t10 = top[:, :10]
        rec_count += torch.bincount(t10.flatten(), minlength=N).float()
        arp += pop[t10].mean(1).sum().item()
        tail_ratio += tail[t10].float().mean(1).sum().item()
        n += len(tgt)
    p = rec_count / rec_count.sum()
    out = {}
    for k in KS:
        out[f"HR@{k}"] = hr[k] / n
        out[f"NDCG@{k}"] = ndcg[k] / n
    out["Cov@10"] = (rec_count > 0).float().mean().item()
    out["Ent@10"] = -(p[p > 0] * p[p > 0].log()).sum().item()  # entropy of exposure
    out["ARP@10"] = arp / n
    out["Tail@10"] = tail_ratio / n
    return out


def fmt(m):
    return " ".join(f"{k}={v:.4f}" for k, v in m.items())


def dump(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
