#!/usr/bin/env bash
# Temporal graph reward = GraphMixer only (JODIE / TGN dropped, 2026-12-16). GPUs 0 and 1 only.
#   bash run_new_experiments.sh 1|2|3     one part
#   bash run_new_experiments.sh all       1 -> 2 -> 3, one after another (never run parts in parallel)
# Every launcher goes through gpu_guard.py: CUDA_DEVICE_ORDER=PCI_BUS_ID, a job starts only if its GPU has
# need + 2 GB free memory, one start per GPU per 30 s, OOM jobs are re-queued (max 3) and 8 OOMs in a row stop it.
# Finished runs (result.json / signal file) are skipped, so a part can simply be restarted.
set -euo pipefail
PY=~/miniconda3/envs/seqrl/bin/python
R=~/ReRe
part=${1:?usage: bash run_new_experiments.sh 1|2|3|all}

run_part() {
case $1 in
1)  # (1) offline: SASRec + GRPO with the GraphMixer reward g_t (predict-then-update, no future / own-target edge)
    #     same grid as the static graph rewards of plan A: lr {1e-5,1e-4} x kl {1e-2,1e-1,1} x lam {0.1,0.5,1} x 3 seeds
    #     = 162 runs (12 already finished on 12-15 are skipped)
    cd $R/tgrec
    for ds in Industrial Office Toys; do   # signal files exist since 12-15; only regenerated if missing
      [ -f $R/seqrl/graph_cache/$ds/tg_graphmixer_rows.pt ] || \
        CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 $PY offline_signal.py --dataset $ds --model graphmixer
    done
    cd $R/seqrl
    $PY sweep.py --gpus 0,1 --per_gpu 3 --methods grpo_tg_graphmixer \
        --lrs 1e-5,1e-4 --kls 1e-2,1e-1,1 --lams 0.1,0.5,1 --epochs 40 | tee -a sweep_tg.log
    $PY sweep_summary.py --md sweep_results.md
    ;;
2)  # (2) semi-online with LightGCN retrained per quarter (lgcn_prev: graph < block, lgcn_incl: graph incl. block)
    #     2 signals x ep {3,10} x kl {0.1,1} x lam {0.1,0.5} x 3 seeds x 3 datasets = 144 runs (37 finished) + Toys signal
    cd $R/semionline
    $PY run_semi.py --methods grpo_lgcn_prev,grpo_lgcn_incl --slots 0:3,1:3 | tee -a grid_lgcn.log
    $PY summarize_semi.py --md results.md
    ;;
3)  # (3) semi-online with the GraphMixer signal (trained on rows < B0, early stop on B0, then streamed)
    #     3 signals + ep {3,10} x kl {0.1,1} x lam {0.1,0.5} x 3 seeds x 3 datasets = 72 runs
    cd $R/semionline
    $PY run_semi.py --methods grpo_tg_graphmixer --tg_models graphmixer \
        --tg_args "--lr 3e-4 --patience 10 --epochs 80" --slots 0:3,1:3 --tg_slots 0:1,1:1 | tee -a grid_tg.log
    $PY summarize_semi.py --md results.md
    ;;
*)  echo "unknown part $1"; exit 1 ;;
esac
}

if [ "$part" = all ]; then
  for p in 1 2 3; do run_part $p; done
else
  run_part $part
fi
