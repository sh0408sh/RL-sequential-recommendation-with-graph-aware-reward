"""Temporal graph recommenders with one interface, re-implemented for full-ranking evaluation.

State (not learned): node memory, last update time, and the K most recent neighbors of every node
(neighbor id, time, edge feature), kept in fixed-size buffers on the GPU.

Every model has learnable static node embeddings (the graph has no node features, and an item must be
identifiable for full ranking) and scores a (user, item) pair by a dot product of their embeddings,
so all items can be ranked at once.

  jodie      : GRU memory for users and items (message = other endpoint, time gap, rating);
               user embedding = memory projected by the time since the user's last interaction.
  tgn        : the same GRU memory + one layer of temporal graph attention over the K recent neighbors.
  graphmixer : no memory; MLP-Mixer over the K recent links (fixed time encoding + rating) plus the mean
               static embedding of the K recent neighbors.

Memory gradients follow TGN: the messages of batch b-1 update the memory at the start of batch b inside the
computation graph, so the GRU is trained by the loss of batch b; the memory is detached afterwards.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class TimeEnc(nn.Module):
    """cos(w * dt + b), dt in days; w spans 1 .. 1e-4 (TGAT / GraphMixer initialisation)."""

    def __init__(self, dim, learn=True):
        super().__init__()
        self.w = nn.Parameter(1.0 / 10 ** torch.linspace(0, 4, dim), requires_grad=learn)
        self.b = nn.Parameter(torch.zeros(dim), requires_grad=learn)

    def forward(self, dt):
        return torch.cos(dt.unsqueeze(-1) * self.w + self.b)


def group(node):
    """Stable grouping of node ids given in stream order -> order, unique ids, group of each entry, rank inside group, counts."""
    order = torch.argsort(node, stable=True)
    uniq, counts = torch.unique_consecutive(node[order], return_counts=True)
    gidx = torch.repeat_interleave(torch.arange(len(uniq), device=node.device), counts)
    rank = torch.arange(len(order), device=node.device) - (torch.cumsum(counts, 0) - counts)[gidx]
    return order, uniq, gidx, rank, counts


def both_ways(src, dst, t, e):
    return torch.cat([src, dst]), torch.cat([dst, src]), torch.cat([t, t]), torch.cat([e, e])


class State:
    def __init__(self, n_nodes, dim, K, device):
        self.n, self.d, self.K, self.dev = n_nodes, dim, K, device
        self.reset()

    def reset(self):
        n, K, dev = self.n, self.K, self.dev
        self.mem = torch.zeros(n, self.d, device=dev)
        self.last_t = torch.zeros(n, device=dev)
        self.nbr = torch.full((n, K), -1, dtype=torch.long, device=dev)  # oldest .. newest, -1 = empty
        self.nbr_t = torch.zeros(n, K, device=dev)
        self.nbr_e = torch.zeros(n, K, device=dev)

    @torch.no_grad()
    def push(self, src, dst, t, e):
        """Append the edges to both endpoints' neighbor buffers, keeping the K most recent."""
        node, other, tt, ee = both_ways(src, dst, t, e)
        order, uniq, gidx, rank, counts = group(node)
        K, C, G = self.K, int(counts.max()), len(uniq)
        win = counts[:, None] + torch.arange(K, device=self.dev)[None]  # last K of [old K | new c]
        for buf, new, fill in ((self.nbr, other[order], -1), (self.nbr_t, tt[order], 0.0), (self.nbr_e, ee[order], 0.0)):
            cat = torch.full((G, K + C), fill, dtype=buf.dtype, device=self.dev)
            cat[:, :K] = buf[uniq]
            cat[gidx, K + rank] = new
            buf[uniq] = cat.gather(1, win)


class Base(nn.Module):
    has_memory = False

    def __init__(self, n_nodes, dim, K, dropout):
        super().__init__()
        self.d, self.K = dim, K
        self.static = nn.Embedding(n_nodes, dim)
        nn.init.normal_(self.static.weight, std=0.1)
        self.drop = nn.Dropout(dropout)

    U, user_static = 0, True  # set by train.py

    def stat(self, nodes):
        """Static embedding; with user_static=False users have none (inductive, like SASRec)."""
        x = self.static(nodes)
        return x if self.user_static else x * (nodes >= self.U).unsqueeze(-1).float()

    def mem_update(self, st, src, dst, t, e):
        return None

    def embed(self, st, mem, last, nodes, t, is_user):
        raise NotImplementedError


class MemoryBase(Base):
    has_memory = True

    def __init__(self, n_nodes, dim, K, dropout):
        super().__init__(n_nodes, dim, K, dropout)
        self.te = TimeEnc(dim)
        self.gru = nn.GRUCell(2 * dim + 1, dim)

    def mem_update(self, st, src, dst, t, e):
        """Apply the batch's messages to the memory of its nodes, one interaction at a time per node.
        Message = [memory + static of the other endpoint (before this batch), time gap, rating]."""
        node, other, tt, ee = both_ways(src, dst, t, e)
        order, uniq, gidx, rank, counts = group(node)
        other, tt, ee = other[order], tt[order], ee[order]
        x_other = st.mem[other] + self.stat(other)
        cur, cur_t = st.mem[uniq], st.last_t[uniq]
        for r in range(int(counts.max())):
            sel = rank == r
            g = gidx[sel]
            msg = torch.cat([x_other[sel], self.te(tt[sel] - cur_t[g]), ee[sel, None]], -1)
            cur = cur.index_put((g,), self.gru(msg, cur[g]))
            cur_t = cur_t.index_put((g,), tt[sel])
        return uniq, cur, cur_t


class JODIE(MemoryBase):
    def __init__(self, n_nodes, dim, K, dropout):
        super().__init__(n_nodes, dim, K, dropout)
        self.proj = nn.Linear(1, dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        self.out_u = nn.Linear(2 * dim, dim)
        self.out_i = nn.Linear(2 * dim, dim)

    def embed(self, st, mem, last, nodes, t, is_user):
        m = mem[nodes]
        if is_user:  # JODIE projection: the embedding drifts with the time since the last interaction
            m = m * (1 + self.proj(torch.log1p((t - last[nodes]).clamp(min=0))[:, None]))
        out = self.out_u if is_user else self.out_i
        return out(self.drop(torch.cat([m, self.stat(nodes)], -1)))


class TGN(MemoryBase):
    def __init__(self, n_nodes, dim, K, dropout):
        super().__init__(n_nodes, dim, K, dropout)
        self.wq = nn.Linear(2 * dim, dim)
        self.wk = nn.Linear(2 * dim + 1, dim)
        self.wv = nn.Linear(2 * dim + 1, dim)
        self.merge = nn.Sequential(nn.Linear(2 * dim, dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(dim, dim))

    def embed(self, st, mem, last, nodes, t, is_user):
        x = mem[nodes] + self.stat(nodes)
        nb = st.nbr[nodes]
        valid = nb >= 0
        nbc = nb.clamp(min=0)
        kv = torch.cat([mem[nbc] + self.stat(nbc), st.nbr_e[nodes][..., None], self.te(t[:, None] - st.nbr_t[nodes])], -1)
        q = self.wq(torch.cat([x, self.te(torch.zeros_like(t))], -1))
        a = (self.wk(kv) @ q[..., None]).squeeze(-1) / math.sqrt(self.d)
        a = torch.softmax(a.masked_fill(~valid, -1e9), 1) * valid  # no neighbor -> all-zero weights
        h = (self.drop(a)[..., None] * self.wv(kv)).sum(1)
        return self.merge(torch.cat([h, x], -1))


class GraphMixer(Base):
    def __init__(self, n_nodes, dim, K, dropout):
        super().__init__(n_nodes, dim, K, dropout)
        self.te = TimeEnc(dim, learn=False)
        self.inp = nn.Linear(dim + 1, dim)
        self.ln1, self.ln2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.tok = nn.Sequential(nn.Linear(K, K), nn.GELU(), nn.Dropout(dropout), nn.Linear(K, K))
        self.ch = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * dim, dim))
        self.out = nn.Linear(2 * dim, dim)

    def embed(self, st, mem, last, nodes, t, is_user):
        nb = st.nbr[nodes]
        valid = (nb >= 0).float()[..., None]
        cnt = valid.sum(1).clamp(min=1)
        x = self.inp(torch.cat([self.te(t[:, None] - st.nbr_t[nodes]), st.nbr_e[nodes][..., None]], -1)) * valid
        x = x + self.tok(self.ln1(x).transpose(1, 2)).transpose(1, 2)
        x = x + self.ch(self.ln2(x))
        h = (x * valid).sum(1) / cnt
        s = self.stat(nodes) + (self.stat(nb.clamp(min=0)) * valid).sum(1) / cnt
        return self.out(self.drop(torch.cat([h, s], -1)))


MODELS = {"jodie": JODIE, "tgn": TGN, "graphmixer": GraphMixer}
