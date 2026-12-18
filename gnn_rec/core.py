"""LightGCN / NGCF on the user-item graphs rebuilt in data/graph, evaluated on exactly the same
(history -> next item) rows as seqrl, so the numbers are directly comparable to SASRec.

Graph stages (no time leakage):
  train graph    (data/graph/<ds>/ui_train.csv)     -> training, validation
  trainval graph (data/graph/<ds>/ui_trainval.csv)  -> test-time propagation with the trained parameters
"""
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "data")
CSV = {
    "Industrial": ("Amazon", "Industrial_and_Scientific_5_1996-10-2018-11"),
    "Office": ("Amazon", "Office_Products_5_2016-10-2018-11"),
    "Toys": ("Amazon", "Toys_and_Games_5_2016-10-2018-11"),
    "Yelp": ("Yelp", "Yelp_5_2021-1-2021-12"),
}
KS = (5, 10, 20)


def set_seed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class GraphData:
    def __init__(self, dataset, device="cuda"):
        g = os.path.join(DATA, "graph", dataset)
        meta = json.load(open(os.path.join(g, "meta.json")))
        self.n_users, self.n_items, self.device = meta["n_users"], meta["n_items"], device
        users = pd.read_csv(os.path.join(g, "users.csv"))
        uid = dict(zip(users["raw_user_id"], users["user"]))

        self.edges, self.adj, self.seen = {}, {}, {}
        for stage in ["train", "trainval"]:
            ui = pd.read_csv(os.path.join(g, f"ui_{stage}.csv"))
            u = torch.tensor(ui["user"].to_numpy(), device=device)
            i = torch.tensor(ui["item"].to_numpy(), device=device)
            self.edges[stage] = (u, i)
            self.adj[stage] = self.norm_adj(u, i)
            # seen items per user in CSR form (indptr, cols) for masking during evaluation
            order = torch.argsort(u, stable=True)
            indptr = torch.zeros(self.n_users + 1, dtype=torch.long, device=device)
            indptr[1:] = torch.cumsum(torch.bincount(u, minlength=self.n_users), 0)
            self.seen[stage] = (indptr, i[order])

        # evaluation rows = the seqrl rows (same files, same order)
        src, stem = CSV[dataset]
        self.eval = {}
        for split in ["valid", "test"]:
            path = os.path.join(DATA, src, split, f"{stem}.csv")
            if os.path.exists(path):
                df = pd.read_csv(path)
                self.eval[split] = (torch.tensor(df["user_id"].map(uid).to_numpy(), device=device),
                                    torch.tensor(df["item_id"].to_numpy(), device=device))
        tr = pd.read_csv(os.path.join(DATA, src, "train", f"{stem}.csv"))
        self.pop = torch.bincount(torch.tensor(tr["item_id"].to_numpy(), device=device),
                                  minlength=self.n_items).float()  # same popularity as seqrl
        # users that have no edge in the train graph (cold at validation time)
        deg = torch.bincount(self.edges["train"][0], minlength=self.n_users)
        self.cold_valid = (deg[self.eval["valid"][0]] == 0).float().mean().item()

    def norm_adj(self, u, i):
        """Symmetric normalized adjacency D^-1/2 A D^-1/2 of the (U+I) x (U+I) bipartite graph."""
        n = self.n_users + self.n_items
        row = torch.cat([u, i + self.n_users])
        col = torch.cat([i + self.n_users, u])
        deg = torch.bincount(row, minlength=n).float()
        dinv = deg.pow(-0.5)
        dinv[torch.isinf(dinv)] = 0
        val = dinv[row] * dinv[col]
        return torch.sparse_coo_tensor(torch.stack([row, col]), val, (n, n)).coalesce()


# ----------------------------------------------------------------------------- models
class LightGCN(nn.Module):
    def __init__(self, n_users, n_items, dim=64, n_layers=3):
        super().__init__()
        self.n_users, self.n_layers = n_users, n_layers
        self.emb = nn.Embedding(n_users + n_items, dim)
        nn.init.normal_(self.emb.weight, std=0.1)

    def propagate(self, adj):
        x = self.emb.weight
        out = [x]
        for _ in range(self.n_layers):
            x = torch.sparse.mm(adj, x)
            out.append(x)
        h = torch.stack(out).mean(0)
        return h[: self.n_users], h[self.n_users:]


class NGCF(nn.Module):
    """E(l+1) = LeakyReLU((L+I) E W1 + (L E * E) W2), message dropout, l2-normalized layer outputs, concat."""

    def __init__(self, n_users, n_items, dim=64, n_layers=3, dropout=0.1):
        super().__init__()
        self.n_users, self.n_layers = n_users, n_layers
        self.emb = nn.Embedding(n_users + n_items, dim)
        nn.init.xavier_uniform_(self.emb.weight)
        self.W1 = nn.ModuleList([nn.Linear(dim, dim) for _ in range(n_layers)])
        self.W2 = nn.ModuleList([nn.Linear(dim, dim) for _ in range(n_layers)])
        self.drop = nn.Dropout(dropout)

    def propagate(self, adj):
        x = self.emb.weight
        out = [x]
        for l in range(self.n_layers):
            side = torch.sparse.mm(adj, x)
            x = F.leaky_relu(self.W1[l](side + x) + self.W2[l](side * x), 0.2)
            x = self.drop(x)
            out.append(F.normalize(x, dim=1))
        h = torch.cat(out, 1)
        return h[: self.n_users], h[self.n_users:]


def build_model(name, data, cfg):
    if name == "lightgcn":
        return LightGCN(data.n_users, data.n_items, cfg["dim"], cfg["n_layers"])
    return NGCF(data.n_users, data.n_items, cfg["dim"], cfg["n_layers"], cfg.get("dropout", 0.1))


# ----------------------------------------------------------------------------- eval
@torch.no_grad()
def evaluate(model, data, split, stage, batch_size=2048):
    """Full ranking. Returns metrics without masking (same protocol as seqrl) and with the user's
    already-seen items (in the graph of `stage`) removed from the ranking ("mask_" prefix)."""
    model.eval()
    U, I = model.propagate(data.adj[stage])
    users, tgt = data.eval[split]
    N, pop = data.n_items, data.pop
    order = torch.argsort(pop, descending=True)
    tail = torch.ones(N, dtype=torch.bool, device=pop.device)
    tail[order[: int(0.2 * N)]] = False
    res = {}
    for masked in [False, True]:
        hr = {k: 0.0 for k in KS}
        ndcg = {k: 0.0 for k in KS}
        rec_count = torch.zeros(N, device=pop.device)
        arp = tail_r = 0.0
        for s in range(0, len(tgt), batch_size):
            u, t = users[s:s + batch_size], tgt[s:s + batch_size]
            scores = U[u] @ I.T
            if masked:
                indptr, cols = data.seen[stage]
                start, cnt = indptr[u], indptr[u + 1] - indptr[u]
                row = torch.repeat_interleave(torch.arange(len(u), device=u.device), cnt)
                off = torch.arange(len(row), device=u.device) - torch.repeat_interleave(torch.cumsum(cnt, 0) - cnt, cnt)
                scores[row, cols[torch.repeat_interleave(start, cnt) + off]] = -1e9
            top = scores.topk(max(KS), 1).indices
            hit = top == t[:, None]
            rank = torch.where(hit.any(1), hit.float().argmax(1), torch.full_like(t, 10 ** 6))
            for k in KS:
                h = rank < k
                hr[k] += h.sum().item()
                ndcg[k] += (h.float() / torch.log2(rank.float() + 2)).sum().item()
            t10 = top[:, :10]
            rec_count += torch.bincount(t10.flatten(), minlength=N).float()
            arp += pop[t10].mean(1).sum().item()
            tail_r += tail[t10].float().mean(1).sum().item()
        n = len(tgt)
        p = rec_count / rec_count.sum()
        pre = "mask_" if masked else ""
        for k in KS:
            res[f"{pre}HR@{k}"] = hr[k] / n
            res[f"{pre}NDCG@{k}"] = ndcg[k] / n
        res[f"{pre}Cov@10"] = (rec_count > 0).float().mean().item()
        res[f"{pre}Ent@10"] = -(p[p > 0] * p[p > 0].log()).sum().item()
        res[f"{pre}ARP@10"] = arp / n
        res[f"{pre}Tail@10"] = tail_r / n
    return res


def fmt(m, keys=("HR@10", "NDCG@10", "mask_HR@10", "mask_NDCG@10", "Cov@10")):
    return " ".join(f"{k}={m[k]:.4f}" for k in keys if k in m)
