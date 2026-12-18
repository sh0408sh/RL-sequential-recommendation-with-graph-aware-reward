"""Run the first experiment grid on all GPUs.

Phase 1: pretrain SASRec (bce, ce) for every dataset x seed.
Phase 2: fine-tune every method from the ce checkpoint of the same dataset x seed.
Finished runs (result.json exists) are skipped, so the script can be re-run.

python run_all.py --gpus 0,1 --per_gpu 3
"""
import argparse
import itertools
import os
import subprocess
import sys
import time

p = argparse.ArgumentParser()
p.add_argument("--gpus", default="0,1")
p.add_argument("--per_gpu", type=int, default=3)
p.add_argument("--datasets", default="Industrial,Office,Toys")
p.add_argument("--seeds", default="0,1,2")
p.add_argument("--root", default="runs")
p.add_argument("--only", default="", help="comma separated method names to run (default: all)")
args = p.parse_args()

PRETRAIN = {"bce": "--loss bce", "ce": "--loss ce"}
FINETUNE = {
    "ce_cont": "--method ce",
    "dpo_rand": "--method dpo --neg_type random --neg_num 1",
    "dpo_hard": "--method dpo --neg_type hard --neg_num 1",
    "sdpo_hard": "--method dpo --neg_type hard --neg_num 8",
    "grpo_hit": "--method grpo --reward hit --sample sample",
    "grpo_hit_topk": "--method grpo --reward hit --sample topk",
    "grpo_rank_topk": "--method grpo --reward rank --sample topk",
    "grpo_sim": "--method grpo --reward sim --sample sample",
}
only = set(args.only.split(",")) if args.only else None
gpus = args.gpus.split(",")
slots = [g for g in gpus for _ in range(args.per_gpu)]
py = sys.executable


def jobs_for(phase):
    for ds, seed in itertools.product(args.datasets.split(","), args.seeds.split(",")):
        table = PRETRAIN if phase == 1 else FINETUNE
        for name, flags in table.items():
            if only and name not in only:
                continue
            out = f"{args.root}/{ds}/{name}_s{seed}"
            if os.path.exists(f"{out}/result.json"):
                continue
            if phase == 1:
                cmd = f"{py} pretrain.py --dataset {ds} --seed {seed} {flags} --out {out}"
            else:
                cmd = f"{py} finetune.py --dataset {ds} --seed {seed} --init {args.root}/{ds}/ce_s{seed}/best.pt {flags} --out {out}"
            yield out, cmd


def run(jobs):
    jobs, running = list(jobs), {}
    free = list(slots)
    while jobs or running:
        while jobs and free:
            out, cmd = jobs.pop(0)
            gpu = free.pop(0)
            os.makedirs(out, exist_ok=True)
            log = open(f"{out}/train.log", "w")
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu}
            running[subprocess.Popen(cmd.split(), stdout=log, stderr=subprocess.STDOUT, env=env)] = (out, gpu, log)
            print(f"[start gpu{gpu}] {out}", flush=True)
        time.sleep(5)
        for proc in [q for q in running if q.poll() is not None]:
            out, gpu, log = running.pop(proc)
            log.close()
            free.append(gpu)
            print(f"[{'done' if proc.returncode == 0 else 'FAIL ' + str(proc.returncode)}] {out}", flush=True)


if not only or only & set(PRETRAIN):
    run(jobs_for(1))
run(jobs_for(2))
print("ALL DONE")
