"""Temporal (continuous-time dynamic) graph versions of data/graph/<ds>/interactions.csv.

A temporal graph here is the stream of user-item edges ordered by time; repeated interactions stay as
separate edges. Edges are sorted by (timestamp, user, position inside the user), so every user's own
order is preserved (Amazon timestamps are day granularity, so ties are common).

Outputs in graph/<ds>/temporal/:
  ml_<ds>.csv, ml_<ds>.npy, ml_<ds>_node.npy
      TGN / DyGLib "processed" format. Columns u, i, ts, label, idx; nodes are 1-indexed, items are offset
      after users (item node = n_users + item + 1); idx = 1..E; row 0 of the .npy files is a dummy.
      Edge feature = [rating / 5]; node features are zeros (dim 1). label = 0 (no edge labels).
  temporal_data.pt
      dict of tensors for torch_geometric.data.TemporalData(**d): src (user), dst (n_users + item), t, msg
      (rating / 5), plus item (raw item id), split (0 train / 1 valid / 2 test).
  meta_temporal.json
      sizes, the edge index where valid / test start, and the time boundaries.

Use the split column (or the edge index boundaries) for train/valid/test; they are chronological.

python build_temporal.py
"""
import json
import os

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SPLIT_ID = {"train": 0, "valid": 1, "test": 2}


def build(ds):
    g = os.path.join(HERE, ds)
    meta = json.load(open(os.path.join(g, "meta.json")))
    nU, nI = meta["n_users"], meta["n_items"]
    e = pd.read_csv(os.path.join(g, "interactions.csv"))

    # sanity: inside a user, time never goes backwards
    back = (e.sort_values(["user", "pos"]).groupby("user")["timestamp"].diff() < 0).sum()
    assert back == 0, f"{ds}: {back} edges go back in time inside a user"

    e = e.sort_values(["timestamp", "user", "pos"], kind="stable").reset_index(drop=True)
    split = e["split"].map(SPLIT_ID).to_numpy()
    out = os.path.join(g, "temporal")
    os.makedirs(out, exist_ok=True)

    E = len(e)
    ml = pd.DataFrame({
        "u": e["user"].to_numpy() + 1,
        "i": e["item"].to_numpy() + nU + 1,
        "ts": e["timestamp"].to_numpy(),
        "label": 0,
        "idx": np.arange(1, E + 1),
    })
    ml.to_csv(os.path.join(out, f"ml_{ds}.csv"), index=True)  # TGN reads it with index_col=0
    feat = np.zeros((E + 1, 1), dtype=np.float32)
    feat[1:, 0] = e["rating"].to_numpy() / 5.0
    np.save(os.path.join(out, f"ml_{ds}.npy"), feat)
    np.save(os.path.join(out, f"ml_{ds}_node.npy"), np.zeros((nU + nI + 1, 1), dtype=np.float32))

    torch.save({
        "src": torch.tensor(e["user"].to_numpy()),
        "dst": torch.tensor(e["item"].to_numpy() + nU),
        "t": torch.tensor(e["timestamp"].to_numpy()),
        "msg": torch.tensor(e["rating"].to_numpy() / 5.0, dtype=torch.float).unsqueeze(1),
        "item": torch.tensor(e["item"].to_numpy()),
        "split": torch.tensor(split),
    }, os.path.join(out, "temporal_data.pt"))

    # where each split starts in the time-ordered stream, and how mixed the boundaries are
    info = {"dataset": ds, "n_users": nU, "n_items": nI, "n_nodes": nU + nI, "n_edges": E,
            "t_min": int(e["timestamp"].min()), "t_max": int(e["timestamp"].max()),
            "distinct_timestamps": int(e["timestamp"].nunique()), "splits": {}}
    for s, k in SPLIT_ID.items():
        idx = np.where(split == k)[0]
        if len(idx) == 0:
            continue
        info["splits"][s] = {"edges": int(len(idx)), "first_edge": int(idx.min()), "last_edge": int(idx.max()),
                             "t_first": int(e["timestamp"].iloc[idx.min()]), "t_last": int(e["timestamp"].iloc[idx.max()])}
    # edges whose split disagrees with a pure time cut (only possible at boundary ties)
    order_violation = int((np.maximum.accumulate(split) != split).sum())
    info["edges_out_of_split_order"] = order_violation
    json.dump(info, open(os.path.join(out, "meta_temporal.json"), "w"), indent=2)
    return info


if __name__ == "__main__":
    for ds in ["Industrial", "Office", "Toys", "Yelp"]:
        m = build(ds)
        sp = " ".join(f"{s}[{v['first_edge']}..{v['last_edge']}]" for s, v in m["splits"].items())
        print(f"{ds:10s} nodes={m['n_nodes']} edges={m['n_edges']} distinct_ts={m['distinct_timestamps']} "
              f"out_of_order={m['edges_out_of_split_order']} | {sp}")
