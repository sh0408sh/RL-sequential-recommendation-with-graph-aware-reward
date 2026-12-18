"""Time-ordered interaction stream + evaluation rows identical to seqrl / gnn_rec.

Source: data/graph/<ds>/interactions.csv (stitched user sequences). Node ids: users 0..U-1, items U..U+N-1.
The stream is train edges, then valid edges, then test edges (split column, not a time cut), each part sorted
by (timestamp, user, pos). An edge is a *target* when it is the target of a ReRe row (every interaction except
a user's first-row history); targets of the valid / test parts are exactly the seqrl valid / test rows, which
is checked here. Times are in days since the first interaction.
"""
import ast
import json
import os

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # .../ReRe
AMAZON = {
    "Industrial": "Industrial_and_Scientific_5_1996-10-2018-11",
    "Office": "Office_Products_5_2016-10-2018-11",
    "Toys": "Toys_and_Games_5_2016-10-2018-11",
}
SPLITS = ["train", "valid", "test"]


class Stream:
    def __init__(self, dataset, device="cuda", cut=None):
        """cut = (t0, t1) unix seconds: re-split the stream by time (semi-online), train = edges before t0,
        valid = [t0, t1), test = from t1 on. Default: the ReRe split column."""
        g = os.path.join(ROOT, "data", "graph", dataset)
        meta = json.load(open(os.path.join(g, "meta.json")))
        self.U, self.N = meta["n_users"], meta["n_items"]
        e = pd.read_csv(os.path.join(g, "interactions.csv"))
        users = pd.read_csv(os.path.join(g, "users.csv"))
        uid = dict(zip(users["raw_user_id"], users["user"]))

        # rows of every user in split order then file order (same order build_graph.py stitched them in);
        # row id = position in the train + valid + test files (the global row id of semionline/common.Rows)
        first_len, rows, gid = {}, {}, 0
        for s in SPLITS:
            df = pd.read_csv(os.path.join(ROOT, "data", "Amazon", s, f"{AMAZON[dataset]}.csv"))
            for raw, h, it in zip(df["user_id"], df["history_item_id"], df["item_id"]):
                u = uid[raw]
                if u not in first_len:
                    first_len[u] = len(ast.literal_eval(h))
                rows.setdefault(u, []).append((s, int(it), gid))
                gid += 1
        e["target"] = e["pos"] >= e["user"].map(first_len)
        # check: the targets of each user, in pos order, are that user's rows (item and split)
        t_ = e[e["target"]].sort_values(["user", "pos"])
        exp = [(u, s, it) for u in sorted(rows) for s, it, _ in rows[u]]
        got = list(zip(t_["user"], t_["split"], t_["item"]))
        assert got == exp, f"{dataset}: target edges do not match the seqrl rows"
        e["row"] = -1
        e.loc[t_.index, "row"] = [r for u in sorted(rows) for _, _, r in rows[u]]
        self.n_rows = {s: sum(1 for x in exp if x[1] == s) for s in SPLITS}
        self.R = gid
        if cut is not None:
            ts = e["timestamp"].to_numpy()
            e["split"] = np.where(ts < cut[0], "train", np.where(ts < cut[1], "valid", "test"))

        # inside a day: every user's 1st interaction of the day, then every user's 2nd, ... (a user's own order
        # is kept; the order across users inside a day is unknown anyway) -> batches can hold many users
        e["day_rank"] = e.sort_values(["user", "pos"]).groupby(["user", "timestamp"]).cumcount()
        parts = [e[e["split"] == s].sort_values(["timestamp", "day_rank", "user", "pos"], kind="stable") for s in SPLITS]
        e = pd.concat(parts, ignore_index=True)
        t0 = e["timestamp"].min()
        self._bounds = {}
        self.ranges, start = {}, 0
        for s, p in zip(SPLITS, parts):
            self.ranges[s] = (start, start + len(p))
            start += len(p)
        T = lambda x, dt=torch.long: torch.tensor(np.asarray(x), dtype=dt, device=device)
        self.src = T(e["user"])
        self.dst = T(e["item"] + self.U)  # node id of the item
        self.t = T((e["timestamp"] - t0) / 86400.0, torch.float)
        self.e = T(e["rating"] / 5.0, torch.float)
        self.target = T(e["target"], torch.bool)
        self.row = T(e["row"])  # global row id of a target edge, -1 otherwise
        # popularity = how often an item is a train target (same as seqrl SeqData.pop)
        tr = (e["split"] == "train") & e["target"]
        self.pop = torch.bincount(T(e.loc[tr, "item"]), minlength=self.N).float()
        # users that have no train edge (cold for static GNNs)
        self.warm = torch.zeros(self.U, dtype=torch.bool, device=device)
        self.warm[T(e.loc[e["split"] == "train", "user"].unique())] = True

    def bounds(self, split, bs):
        """Consecutive batches of at most bs edges, cut whenever a user would appear twice, so that every
        earlier interaction of a user is in the state before the next one is predicted (as in SASRec's history;
        40-57% of interactions share the day of the user's previous one)."""
        key = (split, bs)
        if key not in self._bounds:
            a, b = self.ranges[split]
            src = self.src[a:b].tolist()
            cuts, seen = [a], set()
            for k, u in enumerate(src):
                if u in seen or len(seen) == bs:
                    cuts.append(a + k)
                    seen = set()
                seen.add(u)
            cuts.append(b)
            self._bounds[key] = list(zip(cuts[:-1], cuts[1:]))
        return self._bounds[key]

    def batches(self, split, bs):
        for i, j in self.bounds(split, bs):
            yield self.src[i:j], self.dst[i:j], self.t[i:j], self.e[i:j], self.target[i:j]


KS = (5, 10, 20)


class Metrics:
    """Full ranking metrics, same definitions as seqrl.core.evaluate (+ split by warm / cold user)."""

    def __init__(self, pop):
        self.pop = pop
        N = len(pop)
        order = torch.argsort(pop, descending=True)
        self.tail = torch.ones(N, dtype=torch.bool, device=pop.device)
        self.tail[order[: int(0.2 * N)]] = False
        self.rank, self.warm = [], []
        self.rec_count = torch.zeros(N, device=pop.device)
        self.arp = self.tail_ratio = 0.0

    @torch.no_grad()
    def add(self, scores, tgt, warm):
        top = scores.topk(max(KS), dim=1).indices
        hit = top == tgt[:, None]
        self.rank.append(torch.where(hit.any(1), hit.float().argmax(1), torch.full_like(tgt, 10 ** 6)))
        self.warm.append(warm)
        t10 = top[:, :10]
        self.rec_count += torch.bincount(t10.flatten(), minlength=len(self.pop)).float()
        self.arp += self.pop[t10].mean(1).sum().item()
        self.tail_ratio += self.tail[t10].float().mean(1).sum().item()

    def result(self):
        rank, warm = torch.cat(self.rank), torch.cat(self.warm)
        n = len(rank)
        out = {}
        for k in KS:
            out[f"HR@{k}"] = (rank < k).float().mean().item()
            out[f"NDCG@{k}"] = ((rank < k).float() / torch.log2(rank.float() + 2)).mean().item()
        p = self.rec_count / self.rec_count.sum()
        out["Cov@10"] = (self.rec_count > 0).float().mean().item()
        out["Ent@10"] = -(p[p > 0] * p[p > 0].log()).sum().item()
        out["ARP@10"] = self.arp / n
        out["Tail@10"] = self.tail_ratio / n
        for name, m in (("warm", warm), ("cold", ~warm)):
            r = rank[m]
            out[f"{name}_frac"] = m.float().mean().item()
            out[f"{name}_NDCG@10"] = ((r < 10).float() / torch.log2(r.float() + 2)).mean().item() if len(r) else 0.0
        out["n"] = n
        return out
