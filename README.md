# RL-based Sequential Recommendation with Graph-Aware Rewards

Code for the report *Personalized reinforcement learning for Recommendation system*.
A pretrained SASRec policy is fine-tuned with GRPO. Graph-aware rewards give partial credit to non-target
items using a graph signal (PPR, LightGCN, or the temporal graph model GraphMixer):

$$r^{\text{graph}}(x,i) = \mathbb{1}[i=y] + \lambda\,(1-\mathbb{1}[i=y])\,g(x,i),\qquad g(x,i)\in[0,1]\ \text{(top-100, max-normalized)}$$

The graph signal is used only to compute rewards. Inference uses SASRec alone.
Experiments cover an **offline** setting (chronological 80/10/10 split) and a **semi-online** setting
(quarterly blocks; update on $B_{k-1}$, evaluate on $B_k$).

**Origin.** This repository is built on the official implementation of *Reinforced Preference Optimization for
Recommendation* (ReRe; Tan et al., 2025, arXiv:2510.12211): <https://github.com/sober-clever/ReRe>.
The Amazon preprocessing (`data/process.py`) and the processed datasets in `data/Amazon/` come from that
repository. The original ReRe files at the top level
(`sft.py`, `rere.py`, `rere_trainer.py`, `sdpo.py`, `sprec.py`, `evaluate.py`, ...) are kept but **not used**
in the report. The report uses only the directories listed below.

## Layout

| Path | Role | Report |
|---|---|---|
| `data/process.py` | Amazon preprocessing (title filter, 5-core, time window, history ≤ 10) | Sec. 4.1, Table 1 |
| `data/Amazon/{train,valid,test}` | Processed csv files. One row = (history, next item); offline split | |
| `data/graph/build_graph.py` | User–item and item–item graphs and `interactions.csv` from the csv files | |
| `data/graph/build_temporal.py` | Time-ordered edge stream for temporal graph models | |
| `seqrl/` | SASRec pretraining and all offline fine-tuning methods (CE, DPO, GRPO, graph rewards, CE-g) | Sec. 4.2–4.3, Tables 3–4 |
| `gnn_rec/` | LightGCN / NGCF trained with BPR (source of the LightGCN signal) | Sec. 4.1 |
| `tgrec/` | JODIE / TGN / GraphMixer with predict-then-update streaming (source of the GraphMixer signal) | Sec. 3.3 |
| `semionline/` | Semi-online protocol, per-block graph signals, grid and summary | Sec. 4.4, Table 5 |
| `gpu_guard.py` | Shared launcher guard (GPU whitelist, free-memory check, OOM re-queue) | |
| `run_new_experiments.sh` | The last batch of runs (GraphMixer offline, LightGCN and GraphMixer semi-online) | |

## Environment

```bash
conda activate seqrl   # python 3.11, torch 2.11 (cu128), pandas, numpy; tested on RTX 5090
```

`requirements.txt` belongs to the original ReRe LLM code and is not needed for the experiments here.

**GPUs.** All launchers accept `--gpus` / `--slots` and go through `gpu_guard.py`, which allows only GPUs `0,1`,
sets `CUDA_DEVICE_ORDER=PCI_BUS_ID`, and starts a job only if the GPU has enough free memory (requirement + 2 GB).
Jobs that run out of memory are re-queued up to 3 times, and the launcher stops after 8 OOMs in a row.
Every launcher skips finished runs (`result.json` or the signal file already exists), so an interrupted run can
simply be restarted.

## Reproduction

All commands are run from the directory shown, with the `seqrl` environment.

### 0. Data and graphs
`data/Amazon/` already contains the processed Industrial, Office, and Toys files.

```bash
cd data/graph
python build_graph.py        # graph/<ds>/interactions.csv, ui_*.csv, ii_*.csv, meta.json
python build_temporal.py     # graph/<ds>/temporal/
```

### 1. Stage 1: SASRec pretraining (offline)
```bash
cd seqrl
python run_all.py --gpus 0,1 --per_gpu 3 --only ce      # runs/<ds>/ce_s<seed>/best.pt, seeds 0,1,2
# single run: python pretrain.py --dataset Toys --loss ce --seed 0 --out runs/Toys/ce_s0
```
Configuration: 2 layers, 1 head, d=64, dropout 0.2, max length 10, AdamW lr 1e-3, batch 256,
up to 200 epochs, patience 20 on validation NDCG@10 (see Appendix A of the report).

### 2. Graph signals (offline)
```bash
cd gnn_rec && python run_grid.py --gpus 0,1 --models lightgcn --datasets Industrial,Office,Toys
cd ../tgrec && python run_grid.py --gpus 0,1 --models graphmixer
cd ../seqrl
python graph_reward.py --dataset Toys                    # graph_cache/Toys/{ppr,lgcn}_top100.pt
cd ../tgrec
python offline_signal.py --dataset Toys --model graphmixer   # ../seqrl/graph_cache/Toys/tg_graphmixer_rows.pt
```
Repeat the last two commands for `Industrial` and `Office`.

| Signal | File | Key | Graph used |
|---|---|---|---|
| PPR | `ppr_top100.pt` | target item y | Item–item transition graph of the train split, α=0.15 |
| LightGCN | `lgcn_top100.pt` | user u | Best config on validation (seed 0), propagated on the train graph. Users without train edges get no signal |
| GraphMixer | `tg_graphmixer_rows.pt` | row (instance) | Each row is scored from the state before its edge is added (predict-then-update) |

### 3. Stage 2: offline fine-tuning (Tables 3–4)
```bash
cd seqrl
# logged-only methods (default grid)
python sweep.py --gpus 0,1 --per_gpu 3 \
    --methods ce_cont,dpo_rand,dpo_hard,sdpo_hard,grpo_hit,grpo_hit_topk,grpo_rank_topk,grpo_sim
# graph-aware rewards and the non-RL controls
python sweep.py --gpus 0,1 --per_gpu 3 --methods grpo_ppr,grpo_lgcn,grpo_tg_graphmixer \
    --lrs 1e-5,1e-4 --kls 1e-2,1e-1,1 --lams 0.1,0.5,1 --epochs 40
python sweep.py --gpus 0,1 --per_gpu 3 --methods ce_graph_ppr,ce_graph_lgcn \
    --lrs 1e-5,1e-4 --epochs 40
# select configs on validation NDCG@10 and report test
python sweep_summary.py --md sweep_results.md
```
The full search spaces are listed in Appendix B (Table 6) of the report. Outputs go to
`runs_sweep/<ds>/<method>/<config>/s<seed>/result.json`.

Single run example:
```bash
python finetune.py --dataset Toys --init runs/Toys/ce_s0/best.pt --method grpo --reward ppr \
    --lam 0.5 --kl 1 --lr 1e-4 --epochs 40 --out /tmp/grpo_ppr_toys
```

### 4. Semi-online setting (Table 5)
```bash
cd semionline
python run_semi.py --slots 0:3,1:3 --tg_slots 0:1,1:1 --tg_models graphmixer \
    --tg_args "--lr 3e-4 --patience 10 --epochs 80" \
    --methods none,ce,dpo,grpo_hit,grpo_ppr_prev,grpo_lgcn_prev,grpo_tg_graphmixer
python summarize_semi.py --md results.md
```
`run_semi.py` resolves the dependencies itself. It builds the signals (`ppr_signal.py`, `lgcn_signal.py`,
`tg_signal.py`), trains the initial model of each dataset and seed (the `none` run), and then runs every update
method once its inputs exist.

## Files not in the repository

Checkpoints, graph signals, generated graph data, and logs are excluded by `.gitignore` (about 5.5 GB).
Only `result.json` of every run is committed, so the result tables can be rebuilt without retraining:

```bash
cd seqrl && python sweep_summary.py --md sweep_results.md      # Tables 3–4
cd semionline && python summarize_semi.py --md results.md     # Table 5
```

To run new experiments, regenerate the missing files below.

| Missing file(s) | Needed by | How to regenerate |
|---|---|---|
| `data/graph/<ds>/` (`interactions.csv`, `ui_*.csv`, `ii_*.csv`, `meta.json`) | everything that uses a graph | `cd data/graph && python build_graph.py` |
| `data/graph/<ds>/temporal/` | `tgrec` | `cd data/graph && python build_temporal.py` |
| `seqrl/runs/<ds>/ce_s<seed>/best.pt` (Stage 1 SASRec) | offline fine-tuning (`sweep.py`, `finetune.py --init`) | step A |
| `gnn_rec/runs/<ds>/lightgcn/<best>/s0/best.pt` | `seqrl/graph_reward.py` (LightGCN signal) | step B |
| `tgrec/runs/<ds>/graphmixer/<best>/s0/best.pt` | `tgrec/offline_signal.py` (GraphMixer signal) | step B |
| `seqrl/graph_cache/<ds>/{ppr,lgcn}_top100.pt`, `tg_graphmixer_rows.pt` | offline graph rewards and CE-g | step C |
| `semionline/init/<ds>/s<seed>.pt` (initial semi-online model) | every semi-online update | step D |
| `semionline/signals/<ds>/*.pt` | semi-online graph rewards | step D (`run_semi.py` rebuilds them) |
| run checkpoints in `seqrl/runs_sweep/`, `semionline/runs/` | not needed; results are in `result.json` | rerun the method |

**Important.** The launchers (`run_all.py`, `sweep.py`, `gnn_rec/run_grid.py`, `tgrec/run_grid.py`,
`run_semi.py`) skip a run when its `result.json` exists. The committed `result.json` files therefore prevent
them from recreating the checkpoints. Use the single-run commands below, which write to the same directories
(the `result.json` there is overwritten; numbers can differ slightly because GPU training is not bit-exact).

The `<best>` configurations were selected on validation NDCG@10 (mean over seeds):

| | Industrial | Office | Toys |
|---|---|---|---|
| LightGCN | `L3_reg1e-3` | `L3_reg1e-4` | `L3_reg1e-5` |
| GraphMixer | `lr3e-4_K20` | `lr3e-4_K20` | `lr3e-4_K20` |

```bash
# A. Stage 1 SASRec, every dataset and seed
cd seqrl
for ds in Industrial Office Toys; do for s in 0 1 2; do
  python pretrain.py --dataset $ds --loss ce --seed $s --out runs/$ds/ce_s$s
done; done

# B. signal models (seed 0 of the selected configuration)
cd ../gnn_rec
python train.py --model lightgcn --dataset Industrial --n_layers 3 --reg 1e-3 --seed 0 --out runs/Industrial/lightgcn/L3_reg1e-3/s0
python train.py --model lightgcn --dataset Office     --n_layers 3 --reg 1e-4 --seed 0 --out runs/Office/lightgcn/L3_reg1e-4/s0
python train.py --model lightgcn --dataset Toys       --n_layers 3 --reg 1e-5 --seed 0 --out runs/Toys/lightgcn/L3_reg1e-5/s0
cd ../tgrec
for ds in Industrial Office Toys; do
  python train.py --dataset $ds --model graphmixer --lr 3e-4 --K 20 --epochs 40 --seed 0 --out runs/$ds/graphmixer/lr3e-4_K20/s0
done

# C. offline graph signals
for ds in Industrial Office Toys; do
  (cd ../seqrl && python graph_reward.py --dataset $ds)
  python offline_signal.py --dataset $ds --model graphmixer
done

# D. semi-online: initial models first, then the grid (signals are rebuilt automatically)
cd ../semionline
for ds in Industrial Office Toys; do for s in 0 1 2; do
  python semionline.py --dataset $ds --method none --seed $s --out runs/$ds/none/default/s$s
done; done
python run_semi.py --slots 0:3,1:3 --tg_slots 0:1,1:1 --tg_models graphmixer \
    --tg_args "--lr 3e-4 --patience 10 --epochs 80" --methods ...   # as in step 4 above
```
Step D needs the initial models first. `run_semi.py` would otherwise skip the `none` jobs (their `result.json`
exists) and wait for `init/<ds>/s<seed>.pt` forever. To rerun a semi-online method from scratch, delete its
`runs/<ds>/<method>/` directory.

The single-run scripts do not go through `gpu_guard.py`, so choose the GPU with `CUDA_VISIBLE_DEVICES`
(on our server, only GPUs 0 and 1).

## Method names: report ↔ code

| Report | Offline (`seqrl/sweep.py`) | Semi-online (`semionline/run_semi.py`) |
|---|---|---|
| CE (Stage 1) / No update | `ce` (in `runs/`) | `none` |
| CE-cont / CE | `ce_cont` | `ce` |
| DPO (random / hard), S-DPO | `dpo_rand`, `dpo_hard`, `sdpo_hard` | `dpo` (random negative) |
| GRPO-hit | `grpo_hit` | `grpo_hit` |
| GRPO-hit (top-G), GRPO-rank, GRPO-sim | `grpo_hit_topk`, `grpo_rank_topk`, `grpo_sim` | – |
| GRPO-PPR | `grpo_ppr` | `grpo_ppr_prev` |
| GRPO-LightGCN | `grpo_lgcn` | `grpo_lgcn_prev` |
| GRPO-GraphMixer | `grpo_tg_graphmixer` | `grpo_tg_graphmixer` |
| CE-g (PPR / LightGCN) | `ce_graph_ppr`, `ce_graph_lgcn` | – |

In the semi-online code, `*_prev` builds the graph from interactions before the update block only; this is
what the report uses. The `*_incl` variants also include the block's own interactions (each instance's own target
edge). They exist in the code but are not reported. `grpo_tg_jodie` / `grpo_tg_tgn` are also available but
were dropped from the report.

## Implementation notes

- **GRPO** (`seqrl/finetune.py`, `semionline/semionline.py`): G=16 distinct items drawn by Gumbel top-k (τ=1),
  advantage (r − mean)/(std + 1e-4), loss = −A·log π(a) + β·KL(π‖π_ref). The KL is computed exactly over all
  items. Each group is used for one on-policy update with no ratio clipping.
- **Reference policy**: offline, a frozen copy of the Stage 1 checkpoint. Semi-online, the model before each
  update, so the reference moves from block to block.
- **Evaluation**: full ranking over all items with no negative sampling and no masking of history items.
  Metrics are HR/NDCG@{5,10,20}, Coverage/Tail/ARP@10, and warm/cold NDCG@10. Offline checkpoints are selected
  on validation NDCG@10, and the Stage 1 checkpoint (`best_ep = -1`) is also a candidate. Semi-online configs
  are selected on the dev blocks 2017Q3–Q4, and the remaining blocks are reported.
- **Temporal validity**: offline PPR and LightGCN use the whole training graph, which includes each training
  instance's own interaction. GraphMixer never sees an instance's own edge before scoring it.

## Results files

| File | Content |
|---|---|
| `seqrl/sweep_results.md` | Offline: chosen config per method, valid and test metrics (Tables 3–4) |
| `semionline/results.md` | Semi-online: chosen config, reported-block averages, per-block NDCG@10 and Tail@10 (Table 5) |
| `gnn_rec/results.md`, `tgrec/results.md` | Standalone LightGCN / NGCF and temporal graph recommenders (signal model selection) |

## Note on `run_new_experiments.sh`
The script sets `R=~/ReRe` (the original working directory). Change it to this repository's path before
running it from here.
