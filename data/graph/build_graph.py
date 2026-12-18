"""Rebuild graph data from the ReRe sequential csv files.

Every csv row is (user, history <= 10 items with ratings/timestamps, target item). A user's rows extend
each other by one target, so first-row history + all targets = the full sequence (repeats of the same
item on the same day are kept). The script checks that every row's history is reproduced exactly.

Outputs per dataset, in graph/<dataset>/:
  interactions.csv  user, item, rating, timestamp, pos (order inside the user), split
                    split = split of the row where the interaction is the target; the first interaction of
                    a user (history only) gets the split of its timestamp.
  ui_<stage>.csv    (1) user-item bipartite graph: user, item, count, rating (mean), last_ts
  ii_<stage>.csv    (2) item-item transition graph: src, dst, count  (consecutive interactions of a user,
                    directed src -> dst, self loops dropped)
  meta.json         sizes, split boundaries, edge counts

stage = the edges a model may see without leakage:
  train     interactions with split == train          -> train / validate models
  trainval  split in (train, valid)                   -> test-time graph
Item ids are the ReRe ids (row index in info/*.txt); user ids are re-indexed 0..U-1 (users.csv keeps the raw id).

python build_graph.py            # all datasets
"""
import ast
from collections import defaultdict
import json
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATASETS = {
    "Industrial": ("Amazon", "Industrial_and_Scientific_5_1996-10-2018-11"),
    "Office": ("Amazon", "Office_Products_5_2016-10-2018-11"),
    "Toys": ("Amazon", "Toys_and_Games_5_2016-10-2018-11"),
    "Yelp": ("Yelp", "Yelp_5_2021-1-2021-12"),
}
SPLITS = ["train", "valid", "test"]
RANK = {s: i for i, s in enumerate(SPLITS)}


def build(name, src, stem):
    out = os.path.join(HERE, name)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(ROOT, src, "info", f"{stem}.txt")) as f:
        n_items = sum(1 for _ in f)

    # rows of a user, in split order then file order (each row extends the previous one by its target)
    rows = defaultdict(list)
    first_target_ts = {}
    for split in SPLITS:
        path = os.path.join(ROOT, src, split, f"{stem}.csv")
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        first_target_ts[split] = int(df["timestamp"].min())
        for r in df.itertuples(index=False):
            rows[r.user_id].append((split, r))

    def by_time(t):  # split of an interaction that is never a target (a user's first items)
        s = "train"
        for name_, t0 in first_target_ts.items():
            if RANK[name_] > RANK[s] and t >= t0:
                s = name_
        return s

    # stitch: sequence = history of the first row + the target of every row, then check that every
    # row's history is exactly the <=10 items before its target. Repeats (same item, same day) are kept.
    recs, bad = [], 0
    users = sorted(rows)
    for u_idx, raw in enumerate(users):
        first = rows[raw][0][1]
        seq = [(int(i), float(ra), int(t), by_time(int(t))) for i, ra, t in
               zip(ast.literal_eval(first.history_item_id), ast.literal_eval(first.history_rating),
                   ast.literal_eval(first.history_timestamp))]
        for split, r in rows[raw]:
            h = ast.literal_eval(r.history_item_id)
            if [x[0] for x in seq[-len(h):]] != h:
                bad += 1
            seq.append((int(r.item_id), float(r.rating), int(r.timestamp), split))
        for pos, (i, ra, t, s) in enumerate(seq):
            recs.append((u_idx, i, ra, t, pos, s))
    n_rows = sum(len(v) for v in rows.values())
    print(f"{name}: {n_rows - bad}/{n_rows} rows reproduced exactly")
    inter = pd.DataFrame(recs, columns=["user", "item", "rating", "timestamp", "pos", "split"])
    users = pd.Series(users)
    inter.to_csv(os.path.join(out, "interactions.csv"), index=False)
    pd.DataFrame({"user": range(len(users)), "raw_user_id": users}).to_csv(os.path.join(out, "users.csv"), index=False)

    stages = {"train": ["train"], "trainval": ["train", "valid"]}
    edge_counts = {}
    for stage, allowed in stages.items():
        e = inter[inter["split"].isin(allowed)]
        # (1) user-item bipartite
        ui = (e.groupby(["user", "item"])
                .agg(count=("item", "size"), rating=("rating", "mean"), last_ts=("timestamp", "max"))
                .reset_index())
        ui.to_csv(os.path.join(out, f"ui_{stage}.csv"), index=False)
        # (2) item-item transitions between consecutive interactions of the same user
        e = e.sort_values(["user", "pos"])
        nxt = e.groupby("user")["item"].shift(-1)
        tr = pd.DataFrame({"src": e["item"], "dst": nxt}).dropna()
        tr["dst"] = tr["dst"].astype(int)
        tr = tr[tr["src"] != tr["dst"]]
        ii = tr.groupby(["src", "dst"]).size().rename("count").reset_index()
        ii.to_csv(os.path.join(out, f"ii_{stage}.csv"), index=False)
        edge_counts[stage] = {
            "interactions": int(len(e)), "users": int(e["user"].nunique()), "items": int(e["item"].nunique()),
            "ui_edges": int(len(ui)), "ii_edges": int(len(ii)), "ii_transitions": int(ii["count"].sum()),
        }

    # leakage check: nothing in the train stage happens at/after the first valid target
    if "valid" in first_target_ts:
        late = inter[(inter["split"] == "train") & (inter["timestamp"] > first_target_ts["valid"])]
        assert len(late) == 0, f"{name}: {len(late)} train interactions after valid start"

    meta = {
        "dataset": name, "source": f"{src}/{stem}", "n_users": int(len(users)), "n_items": n_items,
        "n_interactions": int(len(inter)), "split_counts": inter["split"].value_counts().to_dict(),
        "first_target_ts": first_target_ts, "stages": edge_counts,
    }
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    return meta


if __name__ == "__main__":
    for name, (src, stem) in DATASETS.items():
        m = build(name, src, stem)
        s = m["stages"]
        print(f"{name:10s} users={m['n_users']} items={m['n_items']} inter={m['n_interactions']} "
              f"split={m['split_counts']} | train: ui={s['train']['ui_edges']} ii={s['train']['ii_edges']} "
              f"| trainval: ui={s['trainval']['ui_edges']} ii={s['trainval']['ii_edges']}")
