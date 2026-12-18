"""Whole semi-online grid with a dependency-aware scheduler. Finished jobs (output exists) are skipped.

  1. PPR signals (ppr_prev, ppr_incl) per dataset
  2. temporal graph signals (tg_jodie, tg_tgn, tg_graphmixer) per dataset   [--tg_slots]
  3. initial model per dataset and seed = the `none` run                     [--slots]
  4. every update method / config, once its initial model and signal exist   [--slots]

python run_semi.py --slots 0:8 --tg_slots 1:3
"""
import argparse
import itertools
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
p = argparse.ArgumentParser()
p.add_argument("--datasets", default="Industrial,Office,Toys")
p.add_argument("--seeds", default="0,1,2")
p.add_argument("--slots", default="0:8", help="gpu:n,... for SASRec jobs (GPUs 0,1 only)")
p.add_argument("--tg_slots", default="1:3", help="gpu:n,... for temporal graph signal jobs")
p.add_argument("--tg_models", default="jodie,tgn,graphmixer")
p.add_argument("--tg_args", default="", help="extra args of tg_signal.py, e.g. '--lr 3e-4 --patience 10 --epochs 80'")
p.add_argument("--need_mb", type=int, default=1500, help="free GPU memory needed to start a SASRec job (plus a 2 GB reserve)")
p.add_argument("--tg_need_mb", type=int, default=6000, help="free GPU memory needed to start a signal job (LightGCN / temporal graph)")
p.add_argument("--methods", default="", help="comma separated subset of methods (default: all); signal jobs follow")
args = p.parse_args()
PY = sys.executable
SIGNALS = ["ppr_prev", "ppr_incl", "lgcn_prev", "lgcn_incl"] + [f"tg_{m}" for m in args.tg_models.split(",")]


def grid():
    """method name -> list of (config name, extra args)."""
    g = {"none": [("default", "")]}
    g["ce"] = [(f"lr{lr}_ep{ep}", f"--lr {lr} --epochs {ep}") for lr, ep in itertools.product(["1e-4", "3e-4"], [1, 3])]
    g["dpo"] = [(f"lr{lr}_beta{b}", f"--lr {lr} --beta {b} --epochs 3") for lr, b in itertools.product(["1e-5", "1e-4"], ["0.1", "1"])]
    g["grpo_hit"] = [(f"ep{ep}_kl{kl}", f"--reward hit --lr 1e-4 --epochs {ep} --kl {kl}")
                     for ep, kl in itertools.product([3, 10], ["0.1", "1"])]
    for s in SIGNALS:
        g[f"grpo_{s}"] = [(f"ep{ep}_kl{kl}_lam{lam}", f"--reward {s} --lr 1e-4 --epochs {ep} --kl {kl} --lam {lam}")
                          for ep, kl, lam in itertools.product([3, 10], ["0.1", "1"], ["0.1", "0.5"])]
    return g


G = {m: c for m, c in grid().items() if not args.methods or m in args.methods.split(",")}
need = {m[5:] for m in G if m.startswith("grpo_") and m != "grpo_hit"}
jobs = []  # (pool, done-file, deps, cmd, cwd)
for ds in args.datasets.split(","):
    sig = lambda s: f"{HERE}/signals/{ds}/{s}.pt"
    if need & {"ppr_prev", "ppr_incl"}:
        jobs.append(("main", sig("ppr_incl"), [], f"{PY} ppr_signal.py --dataset {ds}", HERE))
    if need & {"lgcn_prev", "lgcn_incl"}:
        jobs.append(("main", sig("lgcn_incl"), [], f"{PY} lgcn_signal.py --dataset {ds}", HERE))
    for m in args.tg_models.split(","):
        if f"tg_{m}" in need:
            jobs.append(("tg", sig(f"tg_{m}"), [], f"{PY} tg_signal.py --dataset {ds} --model {m} {args.tg_args}", HERE))
    for seed in args.seeds.split(","):
        init = f"{HERE}/init/{ds}/s{seed}.pt"
        for method, confs in G.items():
            for conf, extra in confs:
                out = f"runs/{ds}/{method}/{conf}/s{seed}"
                base = "grpo" if method.startswith("grpo") else method
                deps = [] if method == "none" or os.path.exists(init) else [init]
                if method != "none" and not os.path.exists(init) and "none" not in G:
                    raise SystemExit(f"{init} is missing: include the `none` method")
                if method.startswith("grpo_") and method != "grpo_hit":
                    deps.append(sig(method[5:]))
                jobs.append(("main", f"{HERE}/{out}/result.json", deps,
                             f"{PY} semionline.py --dataset {ds} --method {base} {extra} --seed {seed} --out {out}", HERE))
jobs = [j for j in jobs if not os.path.exists(j[1])]
# a `none` job creates the initial model; other jobs of that dataset / seed wait for it
pools = {name: [g for x in spec.split(",") for g in [x.split(":")[0]] * int(x.split(":")[1])]
         for name, spec in (("main", args.slots), ("tg", args.tg_slots))}
assert all(g in ("0", "1") for v in pools.values() for g in v), "only GPUs 0 and 1 may be used"
sys.path.insert(0, os.path.dirname(HERE))
from gpu_guard import Guard, env_for  # noqa: E402

# free GPU memory needed to start a job: SASRec updates are small, signal jobs (*.pt: LightGCN / temporal graph) larger
need_of = lambda done: args.tg_need_mb if done.endswith(".pt") else args.need_mb
guard = Guard(need_mb=args.need_mb)
print(f"{len(jobs)} jobs", flush=True)
running, t0 = {}, time.time()
os.makedirs(f"{HERE}/logs", exist_ok=True)
while (jobs and not guard.stopped) or running:
    for j in list(jobs):
        pool, done, deps, cmd, cwd = j
        if not all(os.path.exists(d) for d in deps):
            continue
        gpu = next((g for g in sorted(set(pools[pool])) if guard.can_start(g, need_of(done))), None)
        if gpu is None:
            continue
        pools[pool].remove(gpu)
        jobs.remove(j)
        name = done.replace(HERE + "/", "").replace("/", "_").replace(".pt", "").replace("_result.json", "")
        log = open(f"{HERE}/logs/{name}.log", "w")
        env = {**env_for(gpu, os.environ), "OMP_NUM_THREADS": "2"}
        running[subprocess.Popen(cmd.split(), cwd=cwd, stdout=log, stderr=subprocess.STDOUT, env=env)] = (j, gpu, log, name)
        guard.started(gpu)
    time.sleep(3)
    for proc in [q for q in running if q.poll() is not None]:
        j, gpu, log, name = running.pop(proc)
        log.close()
        pools[j[0]].append(gpu)
        status = guard.finished(name, gpu, proc.returncode, f"{HERE}/logs/{name}.log")
        if status == "retry":
            jobs.append(j)
        print(f"[{status} gpu{gpu}] {name} | {len(jobs)} queued, {len(running)} running, {(time.time() - t0) / 60:.1f} min", flush=True)
    if jobs and not running and not guard.stopped and not any(all(os.path.exists(d) for d in j[2]) for j in jobs):
        print("remaining jobs wait for files that no job will create:", [j[1] for j in jobs][:5])
        break
print("STOPPED by gpu_guard" if guard.stopped else "ALL DONE")
