"""Shared launch guard for the experiment launchers (seqrl/sweep.py, semionline/run_semi.py).

Lessons of the 2026-12-15 run: another user's 28 GB process filled GPU 0, every job died of OOM within seconds,
the freed slot immediately started the next job, and the whole queue failed in 6 minutes. So:
  * only GPUs 0 and 1, with CUDA_DEVICE_ORDER=PCI_BUS_ID so CUDA index == nvidia-smi index
  * a job starts only if nvidia-smi reports enough free memory on its GPU (need_mb + reserve_mb)
  * at most one start per GPU every `cooldown` seconds (new jobs have not allocated yet when nvidia-smi is read)
  * a job that died of OOM is re-queued (up to `retries` times) and its GPU is paused for `backoff` seconds
  * many OOMs in a row stop the launcher instead of burning the queue
  * if nvidia-smi does not answer (hung driver), nothing is launched
"""
import re
import subprocess
import time

ALLOWED = ("0", "1")
OOM = re.compile(r"out of memory|OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED|CUDNN_STATUS_ALLOC_FAILED")


def env_for(gpu, base):
    assert gpu in ALLOWED, f"GPU {gpu} is not allowed (only {ALLOWED})"
    return {**base, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": gpu}


def free_mb(gpu, timeout=20):
    """Free memory of one GPU in MiB from nvidia-smi, or None if it does not answer.
    A hung nvidia-smi is left behind (it cannot be killed in D state) instead of being waited for."""
    proc = subprocess.Popen(["nvidia-smi", "-i", gpu, "--query-gpu=memory.free,pci.bus_id", "--format=csv,noheader,nounits"],
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                            env={"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "PATH": "/usr/bin:/bin"})
    t0 = time.time()
    while proc.poll() is None:
        if time.time() - t0 > timeout:
            proc.kill()
            return None
        time.sleep(0.2)
    try:
        return int(proc.stdout.read().split(",")[0])
    except (ValueError, IndexError):
        return None


def died_of_oom(log_path):
    try:
        with open(log_path, errors="ignore") as f:
            return bool(OOM.search(f.read()[-20000:]))
    except OSError:
        return False


class Guard:
    def __init__(self, need_mb=1500, reserve_mb=2000, cooldown=30, backoff=300, retries=3, max_oom_streak=8):
        self.need_mb, self.reserve_mb, self.cooldown, self.backoff = need_mb, reserve_mb, cooldown, backoff
        self.retries, self.max_oom_streak = retries, max_oom_streak
        self.next_ok = {g: 0.0 for g in ALLOWED}
        self.tries, self.oom_streak = {}, 0
        self.smi_down_since = None
        self.stopped = False

    def can_start(self, gpu, need_mb=None):
        if self.stopped or time.time() < self.next_ok[gpu]:
            return False
        free = free_mb(gpu)
        if free is None:
            if self.smi_down_since is None:
                self.smi_down_since = time.time()
                print(f"[guard] nvidia-smi does not answer for GPU {gpu}: not launching", flush=True)
            self.next_ok[gpu] = time.time() + 60
            return False
        self.smi_down_since = None
        if free < (need_mb or self.need_mb) + self.reserve_mb:
            self.next_ok[gpu] = time.time() + 30
            return False
        return True

    def started(self, gpu):
        self.next_ok[gpu] = time.time() + self.cooldown

    def finished(self, key, gpu, returncode, log_path):
        """'done', 'retry' (put the job back) or 'fail'. After too many OOMs in a row `stopped` is set:
        no new job starts and the launcher should exit once the running jobs finish."""
        if returncode == 0:
            self.oom_streak = 0
            return "done"
        if not died_of_oom(log_path):
            self.oom_streak = 0
            return "fail"
        self.oom_streak += 1
        self.next_ok[gpu] = time.time() + self.backoff
        if self.oom_streak >= self.max_oom_streak and not self.stopped:
            self.stopped = True
            print(f"[guard] {self.oom_streak} OOMs in a row: no new jobs; exiting after the running ones finish", flush=True)
        self.tries[key] = self.tries.get(key, 0) + 1
        return "retry" if self.tries[key] <= self.retries else "fail"
