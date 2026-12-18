# tgrec: temporal (dynamic) graph recommenders

JODIE, TGN and GraphMixer re-implemented with one interface, plus Pop and EdgeBank. They are evaluated on the
same rows and with the same full-ranking metrics as `seqrl` (SASRec) and `gnn_rec` (LightGCN, NGCF).

## Data and protocol
- Input: `data/graph/<ds>/interactions.csv`, the stitched user sequences. Nodes are users `0..U-1` and items `U..U+N-1`.
- Edge feature: rating / 5.
- Stream order: train edges, then valid, then test. Parts are split by the `split` column, not by a time cut.
- Inside each part, edges are ordered by day, then the user's k-th interaction of that day, then user. This keeps every user's own order. The order across users inside a day is unknown in the data anyway.
- Batches hold at most 200 edges and are cut whenever a user would appear twice. So every earlier interaction of a user is in the state before the next one is predicted, as in SASRec's history. 40–57% of interactions fall on the same day as the user's previous one.
- For each batch the model first predicts, then adds the batch to the state (memory, last update time, the K most recent neighbors).
- Targets are the edges that are targets of ReRe rows. `data.Stream` checks that the valid/test targets are exactly the seqrl rows.
- Loss: sampled softmax CE for train targets: the targets plus 1024 uniform items shared by the batch (`--n_neg 0` = all items). Full CE made a Toys epoch take 12–21 min. Evaluation always ranks all items.
- Each epoch:
  1. Reset the state.
  2. Stream train (training).
  3. Stream valid (scoring).
  4. Early stopping on valid NDCG@10, patience 5.
- Final evaluation:
  1. Load the best weights.
  2. Replay train.
  3. Score valid, then test, while streaming on.
- Scoring is the dot product of user and item embeddings, so all items are ranked at once.
- Metrics: HR/NDCG@{5,10,20}, Cov/Ent/ARP/Tail@10, and NDCG@10 split into warm users (with a train interaction) and cold users.

## Models (`models.py`)
- **jodie**: GRU memory per node. Message = [memory + static embedding of the other endpoint, time encoding of the gap, rating]. The user embedding is the memory scaled by `1 + w·log(1 + Δt)`.
- **tgn**: the same memory plus one layer of temporal attention over the K=10 most recent neighbors.
- **graphmixer**: no memory. MLP-Mixer over the K=20 most recent links (fixed cosine time encoding + rating), plus the mean static embedding of those neighbors.
- Memory gradients use the TGN trick: batch b−1's messages update the memory inside batch b's graph.
- Static node embeddings are for items only by default (`--user_static 0`). Users are represented inductively through memory and neighbors. With user embeddings, valid NDCG dropped after 1–2 epochs (memorization).
- Not included: DyGFormer. It encodes each (user, item) pair jointly, so full ranking over 3.5k–11k items per row is too costly.

## Files
- `data.py`: stream, batching, metrics.
- `models.py`: the three models.
- `train.py`: one run.
- `baselines.py`: Pop and EdgeBank.
- `run_grid.py`: grid over lr {1e-3, 3e-4} × 3 models × 3 datasets × 3 seeds. Default GPUs 0,1.
- `subgroup.py`: warm/cold NDCG@10 of SASRec and GNN.
- `summarize.py`: one table with all families, written to `results.md`.

```
python baselines.py
python run_grid.py --gpus 0,1 --per_gpu 8
python subgroup.py && python summarize.py --md results.md
```
