"""Grid for LightGCN / NGCF on GPUs 0,1. Finished runs are skipped.

python run_grid.py [--gpus 0,1 --per_gpu 5]
"""
import argparse
import itertools
import os
import subprocess
import sys
import time

p = argparse.ArgumentParser()
p.add_argument("--gpus", default="0,1")
p.add_argument("--per_gpu", type=int, default=5)
p.add_argument("--datasets", default="Industrial,Office,Toys,Yelp")
p.add_argument("--models", default="lightgcn,ngcf")
p.add_argument("--layers", default="1,2,3")
p.add_argument("--regs", default="1e-5,1e-4,1e-3")
p.add_argument("--seeds", default="0,1,2")
p.add_argument("--root", default="runs")
args = p.parse_args()

todo = []
for ds, m, L, reg, seed in itertools.product(args.datasets.split(","), args.models.split(","), args.layers.split(","),
                                             args.regs.split(","), args.seeds.split(",")):
    out = f"{args.root}/{ds}/{m}/L{L}_reg{reg}/s{seed}"
    if not os.path.exists(f"{out}/result.json"):
        todo.append((out, f"{sys.executable} -W ignore train.py --model {m} --dataset {ds} --n_layers {L} "
                          f"--reg {reg} --seed {seed} --out {out}"))
print(f"{len(todo)} runs on gpus {args.gpus} x {args.per_gpu}", flush=True)
free = [g for g in args.gpus.split(",") for _ in range(args.per_gpu)]
running, done, t0 = {}, 0, time.time()
while todo or running:
    while todo and free:
        out, cmd = todo.pop(0)
        gpu = free.pop(0)
        os.makedirs(out, exist_ok=True)
        log = open(f"{out}/train.log", "w")
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu}
        running[subprocess.Popen(cmd.split(), stdout=log, stderr=subprocess.STDOUT, env=env)] = (out, gpu, log)
    time.sleep(3)
    for proc in [q for q in running if q.poll() is not None]:
        out, gpu, log = running.pop(proc)
        log.close()
        free.append(gpu)
        done += 1
        status = "done" if proc.returncode == 0 else f"FAIL {proc.returncode}"
        print(f"[{status}] {done} finished, {len(todo)} queued, {(time.time() - t0) / 60:.1f} min | {out}", flush=True)
print("ALL DONE")
