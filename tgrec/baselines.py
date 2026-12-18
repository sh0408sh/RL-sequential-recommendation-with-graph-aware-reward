"""Non-learned baselines on the same stream, rows and metrics.

  pop      : train-target popularity (fixed)
  edgebank : EdgeBank (Poursafaei et al., 2022) for ranking -- items the user interacted with earlier in the
             stream first (most recent first), all other items by popularity. Shows how much repeat
             interactions alone are worth.

python baselines.py   (writes runs/<ds>/<name>/default/s0/result.json)
"""
import json
import os

import torch

from data import Metrics, Stream

dev = "cuda"
for ds in ["Industrial", "Office", "Toys"]:
    S = Stream(ds, dev)
    U, N = S.U, S.N
    popn = S.pop / S.pop.max()
    for name in ["pop", "edgebank"]:
        seen = torch.full((U, N), -1.0, device=dev)  # last time (days) the user interacted with the item
        res = {}
        for split in ["train", "valid", "test"]:
            m = Metrics(S.pop)
            for src, dst, t, e, tgt in S.batches(split, 200):
                if split != "train" and tgt.any():
                    u = src[tgt]
                    if name == "pop":
                        sc = popn.expand(len(u), N)
                    else:
                        s = seen[u]
                        sc = torch.where(s >= 0, 1e4 + s, popn)
                    m.add(sc, dst[tgt] - U, S.warm[u])
                seen[src, dst - U] = t  # after predicting the batch
            if split != "train":
                res[split] = m.result()
        out = f"runs/{ds}/{name}/default/s0"
        os.makedirs(out, exist_ok=True)
        json.dump({"args": {"dataset": ds, "model": name}, "best_epoch": -1, **res}, open(f"{out}/result.json", "w"), indent=2)
        print(f"{ds:10s} {name:8s} valid NDCG@10 {res['valid']['NDCG@10']:.4f} | test HR@10 {res['test']['HR@10']:.4f} "
              f"NDCG@10 {res['test']['NDCG@10']:.4f} Cov@10 {res['test']['Cov@10']:.3f} Tail@10 {res['test']['Tail@10']:.3f}")
