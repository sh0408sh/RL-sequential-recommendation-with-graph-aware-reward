"""Shared pieces of the semi-online protocol.

Rows: every ReRe row (train + valid + test files, in file order = the global row id used everywhere here and by
tgrec's --dump_g). Each row is (history <= 10, target, user, target time).
Blocks: rows are grouped by the calendar quarter of the target time. Rows before `start` pretrain the initial
model; the first block B0 is its early-stopping set and the first update block. A trailing quarter with fewer
than `min_rows` rows is merged into the previous block.

Protocol (semionline.py): for k = 1..K, update the model on B_{k-1} (reference policy = the model before that
update), then score B_k with the updated model before it sees B_k.
"""
import ast
import os
import sys

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "seqrl"))
from core import AMAZON, SeqData  # noqa: E402

SPLITS = ["train", "valid", "test"]


class Rows:
    def __init__(self, dataset, device="cuda"):
        sd = SeqData(os.path.join(ROOT, "data", "Amazon"), dataset, device=device)
        self.N = sd.n_items
        seq, tgt, user, ts, last_ts, first_ts = [], [], [], [], [], []
        for s in SPLITS:
            a, b = sd.splits[s]
            seq.append(a)
            tgt.append(b)
            user.append(sd.users[s])
            df = pd.read_csv(os.path.join(ROOT, "data", "Amazon", s, f"{AMAZON[dataset]}.csv"),
                             usecols=["timestamp", "history_timestamp"])
            ht = df["history_timestamp"].map(ast.literal_eval)
            ts.append(df["timestamp"].to_numpy(np.int64))
            last_ts.append(ht.map(lambda x: x[-1]).to_numpy(np.int64))
            first_ts.append(ht.map(lambda x: x[0]).to_numpy(np.int64))
        self.seq, self.tgt, self.user = torch.cat(seq), torch.cat(tgt), torch.cat(user)
        self.ts = np.concatenate(ts)
        self.same_day = torch.tensor(self.ts == np.concatenate(last_ts), device=device)
        # first interaction time of every user (warm at block start = the user interacted before it)
        u = self.user.cpu().numpy()
        f = np.concatenate(first_ts)
        self.user_first = np.full(u.max() + 1, np.iinfo(np.int64).max, dtype=np.int64)
        np.minimum.at(self.user_first, u, f)
        self.R = len(self.tgt)
        self.device = device

    def idx(self, mask):
        return torch.tensor(np.nonzero(mask)[0], device=self.device)

    def pop_before(self, t0):
        """Popularity = how often an item was a target before t0 (time-consistent version of SeqData.pop)."""
        m = self.idx(self.ts < t0)
        return torch.bincount(self.tgt[m], minlength=self.N).float()

    def warm(self, rows, t0):
        return torch.tensor(self.user_first[self.user[rows].cpu().numpy()] < t0, device=self.device)


def quarter_start(q):
    return int(pd.Timestamp(q.start_time).value // 10 ** 9)


def make_blocks(ts, start="2017Q2", min_rows=1000):
    """-> pre-mask, list of blocks {name, mask, t0, t1} (t1 exclusive)."""
    q = pd.PeriodIndex(pd.to_datetime(ts, unit="s"), freq="Q")
    s = pd.Period(start, "Q")
    pre = np.asarray(q < s)
    blocks = []
    for p in sorted(set(q[q >= s])):
        m = np.asarray(q == p)
        b = {"name": str(p), "mask": m, "t0": quarter_start(p), "t1": quarter_start(p + 1)}
        if m.sum() < min_rows and blocks:
            last = blocks[-1]
            last.update(name=last["name"].split("+")[0] + "+", mask=last["mask"] | m, t1=b["t1"])
        else:
            blocks.append(b)
    return pre, blocks


def load_signal(path, R, device):
    """Per-row graph signal: idx [R, K] item ids (-1 = none), val [R, K] in [0, 1]."""
    d = torch.load(path, map_location=device)
    assert d["idx"].shape[0] == R, f"{path}: {d['idx'].shape[0]} rows, expected {R}"
    return d["idx"].long(), d["val"].float()
