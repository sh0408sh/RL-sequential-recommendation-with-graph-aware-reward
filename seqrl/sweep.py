"""Hyperparameter sweep of the fine-tuning methods (stage 2), starting from runs/<ds>/ce_s<seed>/best.pt.

  ce_cont              : lr
  dpo_rand/hard, sdpo  : lr x beta
  grpo_*               : lr x kl
Outputs go to runs_sweep/<ds>/<method>/<config>/s<seed>/; finished runs are skipped.
Pick configs with sweep_summary.py (selection on valid, report test).

python sweep.py --gpus 0,1 --per_gpu 4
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
p.add_argument("--need_mb", type=int, default=1500, help="free GPU memory needed to start a job (plus a 2 GB reserve)")
p.add_argument("--datasets", default="Industrial,Office,Toys")
p.add_argument("--seeds", default="0,1,2")
p.add_argument("--init_root", default="runs")
p.add_argument("--root", default="runs_sweep")
p.add_argument("--lrs", default="1e-5,3e-5,1e-4")
p.add_argument("--betas", default="0.1,1")
p.add_argument("--kls", default="1e-3,1e-2")
p.add_argument("--lams", default="0.1,0.5,1", help="graph reward weight (grpo_ppr / grpo_lgcn)")
p.add_argument("--epss", default="0.1,0.3,0.5", help="graph soft-label weight (ce_graph_*)")
p.add_argument("--methods", default="", help="comma separated subset (default: all)")
p.add_argument("--epochs", type=int, default=20, help="non-default values are added to the config name")
args = p.parse_args()

LRS, BETAS, KLS = args.lrs.split(","), args.betas.split(","), args.kls.split(",")
LAMS, EPSS = args.lams.split(","), args.epss.split(",")
# method -> (flags, [(hyperparameter, values), ...]); every method also sweeps --lr
METHODS = {
    "ce_cont": ("--method ce", []),
    "dpo_rand": ("--method dpo --neg_type random --neg_num 1", [("beta", BETAS)]),
    "dpo_hard": ("--method dpo --neg_type hard --neg_num 1", [("beta", BETAS)]),
    "sdpo_hard": ("--method dpo --neg_type hard --neg_num 8", [("beta", BETAS)]),
    "grpo_hit": ("--method grpo --reward hit --sample sample", [("kl", KLS)]),
    "grpo_hit_topk": ("--method grpo --reward hit --sample topk", [("kl", KLS)]),
    "grpo_rank_topk": ("--method grpo --reward rank --sample topk", [("kl", KLS)]),
    "grpo_sim": ("--method grpo --reward sim --sample sample", [("kl", KLS)]),
    # graph rewards (A) and their non-RL controls with the same graph information
    "grpo_ppr": ("--method grpo --reward ppr --sample sample", [("kl", KLS), ("lam", LAMS)]),
    "grpo_lgcn": ("--method grpo --reward lgcn --sample sample", [("kl", KLS), ("lam", LAMS)]),
    "ce_graph_ppr": ("--method ce_graph --graph ppr", [("eps", EPSS)]),
    "ce_graph_lgcn": ("--method ce_graph --graph lgcn", [("eps", EPSS)]),
    # temporal graph rewards: per-row g_t from a temporal graph model (../tgrec/offline_signal.py)
    **{f"grpo_tg_{m}": (f"--method grpo --reward signal --sample sample --signal graph_cache/{{ds}}/tg_{m}_rows.pt",
                        [("kl", KLS), ("lam", LAMS)]) for m in ("jodie", "tgn", "graphmixer")},
}


def jobs():
    methods = {k: v for k, v in METHODS.items() if not args.methods or k in args.methods.split(",")}
    for ds, (m, (flags, extra)) in itertools.product(args.datasets.split(","), methods.items()):
        names = [e[0] for e in extra]
        for combo in itertools.product(LRS, *[e[1] for e in extra]):
            lr, vals = combo[0], combo[1:]
            conf = f"lr{lr}" + "".join(f"_{n}{v}" for n, v in zip(names, vals))
            cflags = f"--lr {lr} --epochs {args.epochs}" + "".join(f" --{n} {v}" for n, v in zip(names, vals))
            if args.epochs != 20:
                conf += f"_ep{args.epochs}"
            for seed in args.seeds.split(","):
                out = f"{args.root}/{ds}/{m}/{conf}/s{seed}"
                if os.path.exists(f"{out}/result.json"):
                    continue
                init = f"{args.init_root}/{ds}/ce_s{seed}/best.pt"
                yield out, f"{sys.executable} finetune.py --dataset {ds} --seed {seed} --init {init} {flags.format(ds=ds)} {cflags} --out {out}"


sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gpu_guard import Guard, env_for  # noqa: E402

todo = list(jobs())
print(f"{len(todo)} runs on gpus {args.gpus} x {args.per_gpu}", flush=True)
# --gpus 0,1 --per_gpu 3: at most 3 jobs per GPU; each start also needs free memory on that GPU (gpu_guard)
free = [g for g in args.gpus.split(",") for _ in range(args.per_gpu)]
guard = Guard(need_mb=args.need_mb)
running, done, t0 = {}, 0, time.time()
while (todo and not guard.stopped) or running:
    for gpu in sorted(set(free)):
        if todo and gpu in free and guard.can_start(gpu):
            out, cmd = todo.pop(0)
            free.remove(gpu)
            os.makedirs(out, exist_ok=True)
            log = open(f"{out}/train.log", "w")
            running[subprocess.Popen(cmd.split(), stdout=log, stderr=subprocess.STDOUT, env=env_for(gpu, os.environ))] = (out, cmd, gpu, log)
            guard.started(gpu)
    time.sleep(3)
    for proc in [q for q in running if q.poll() is not None]:
        out, cmd, gpu, log = running.pop(proc)
        log.close()
        free.append(gpu)
        status = guard.finished(out, gpu, proc.returncode, f"{out}/train.log")
        if status == "retry":
            todo.append((out, cmd))
        else:
            done += 1
        print(f"[{status} gpu{gpu}] {done} finished, {len(todo)} queued, {(time.time() - t0) / 60:.1f} min | {out}", flush=True)
print("STOPPED by gpu_guard" if guard.stopped else "ALL DONE")
