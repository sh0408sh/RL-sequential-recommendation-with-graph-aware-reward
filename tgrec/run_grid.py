"""Grid of temporal graph recommenders. runs/<ds>/<model>/<conf>/s<seed>/; finished runs are skipped.

python run_grid.py --gpus 0,1 --per_gpu 8
"""
import argparse
import itertools
import os
import subprocess
import sys
import time


def busy(out):
    """another process is writing this run (train.log touched in the last 15 min)"""
    f = f"{out}/train.log"
    return os.path.exists(f) and time.time() - os.path.getmtime(f) < 900


def n_train():
    r = subprocess.run("pgrep -f 'train.py --dataset'", shell=True, capture_output=True, text=True)
    return len(r.stdout.split())

p = argparse.ArgumentParser()
p.add_argument("--gpus", default="0,1")
p.add_argument("--per_gpu", type=int, default=8)
p.add_argument("--datasets", default="Industrial,Office,Toys")
p.add_argument("--models", default="jodie,tgn,graphmixer")
p.add_argument("--lrs", default="1e-3,3e-4")
p.add_argument("--seeds", default="0,1,2")
p.add_argument("--epochs", type=int, default=40)
p.add_argument("--max_total", type=int, default=16, help="cap on train.py processes on the machine (incl. other launchers)")
args = p.parse_args()
K = {"jodie": 10, "tgn": 10, "graphmixer": 20}  # recent neighbors (JODIE does not read them)

todo = []
for ds, m, lr, seed in itertools.product(args.datasets.split(","), args.models.split(","), args.lrs.split(","), args.seeds.split(",")):
    out = f"runs/{ds}/{m}/lr{lr}_K{K[m]}/s{seed}"
    if not os.path.exists(f"{out}/result.json"):
        todo.append((out, f"{sys.executable} train.py --dataset {ds} --model {m} --lr {lr} --K {K[m]} "
                          f"--epochs {args.epochs} --seed {seed} --out {out}"))
# biggest dataset first so the long runs do not end up last
todo.sort(key=lambda x: {"Toys": 0, "Office": 1, "Industrial": 2}.get(x[0].split("/")[1], 3))
print(f"{len(todo)} runs on gpus {args.gpus} x {args.per_gpu}", flush=True)
free = [g for g in args.gpus.split(",") for _ in range(args.per_gpu)]
running, done, t0 = {}, 0, time.time()
while todo or running:
    while todo and free and n_train() < args.max_total:
        out, cmd = todo.pop(0)
        if os.path.exists(f"{out}/result.json") or busy(out):
            print(f"[skip] {out}", flush=True)
            continue
        gpu = free.pop(0)
        os.makedirs(out, exist_ok=True)
        log = open(f"{out}/train.log", "w")
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu, "OMP_NUM_THREADS": "2"}
        running[subprocess.Popen(cmd.split(), stdout=log, stderr=subprocess.STDOUT, env=env)] = (out, gpu, log)
    time.sleep(5)
    for proc in [q for q in running if q.poll() is not None]:
        out, gpu, log = running.pop(proc)
        log.close()
        free.append(gpu)
        done += 1
        status = "done" if proc.returncode == 0 else f"FAIL {proc.returncode}"
        print(f"[{status}] {done} finished, {len(todo)} queued, {(time.time() - t0) / 60:.1f} min | {out}", flush=True)
print("ALL DONE")
