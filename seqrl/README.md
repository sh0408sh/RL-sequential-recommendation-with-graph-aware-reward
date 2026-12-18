# seqrl: SASRec + preference optimization / RL (first experiment)

Env: `conda activate seqrl` (python 3.11, torch cu128, works on RTX 5090).
Data: `../data/Amazon/{train,valid,test}` from ReRe (time-based split, history <= 10, every prefix is a row).

| file | role |
|---|---|
| `core.py` | data loader, SASRec (pre-LN, causal, tied output), full-ranking eval |
| `pretrain.py` | stage 1: SASRec from scratch, `--loss bce` (1 random neg) or `--loss ce` (full softmax) |
| `finetune.py` | stage 2 from a checkpoint: `--method ce` (more CE), `dpo` (S-DPO, random/hard negs), `grpo` |
| `run_all.py` | the grid on all GPUs, skips finished runs |
| `summarize.py` | mean ± std tables over seeds |

GRPO for a one-step recommender: for each history, draw G items (`--sample sample` = Gumbel top-k without
replacement, `topk` = deterministic top-G like ReRe's beam search), reward them, normalize inside the group,
loss = -(A · log π(a)) + kl · KL(π || π_ref) (exact, over all items).
Rewards: `hit` (1 if target), `rank` (ReRe: hit + rank-discounted penalty for wrong items in groups that contain the target),
`sim` (max(hit, cosine to the target in the frozen reference item embeddings)).

Metrics (full ranking, no sampled negatives): HR/NDCG@{5,10,20}; Cov@10 (share of items ever in a top-10),
Ent@10 (entropy of top-10 exposure), ARP@10 (mean train popularity of top-10 items), Tail@10 (share of top-10 from the 80% least popular items).
Model selection: best valid NDCG@10 (fine-tuning can select epoch -1 = the starting checkpoint).

```bash
python run_all.py --gpus 0,1 --per_gpu 3
python summarize.py --md results.md
```
