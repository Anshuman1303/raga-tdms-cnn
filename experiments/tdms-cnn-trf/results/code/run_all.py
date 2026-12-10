"""Resumable driver: one process per unit (task, setting, seed, fold); units whose fold<k>_metrics.json exists
are skipped.

GPU sharing: before each unit the driver atomically creates experiments/gpu.lock (O_CREAT | O_EXCL) holding
pid, owner and timestamp, and deletes it when the unit's process ends. If the lock exists it waits (20 s
between tries); a lock whose pid is no longer running is treated as stale and removed. Before each unit the
driver also waits while the GPU is above 80 C. GPU temperature / utilisation / memory are logged every 30 s
to work/gpu_log.csv; events go to work/driver_events.jsonl.

Usage: python run_all.py --device cuda [--tasks thaat raga] [--seeds 42 142 242]
"""
import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import LOCK, N_FOLDS, WORK
from train_unit import SETTINGS, gpu_temp

HERE = os.path.dirname(os.path.abspath(__file__))
OWNER = "trf"


def event(**kw):
    kw["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(os.path.join(WORK, "driver_events.jsonl"), "a") as f:
        f.write(json.dumps(kw) + "\n")
    print(kw, flush=True)


def pid_alive(pid):
    try:
        r = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH", "/FO", "CSV"], capture_output=True,
                           text=True, timeout=20)
        return f'"{pid}"' in r.stdout
    except Exception:
        return True  # unknown: do not treat as stale


def acquire_lock():
    waited = 0
    while True:
        try:
            fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, json.dumps({"pid": os.getpid(), "owner": OWNER,
                                     "time": time.strftime("%Y-%m-%d %H:%M:%S")}).encode())
            os.close(fd)
            if waited:
                event(msg="lock acquired after waiting", seconds=waited)
            return
        except FileExistsError:
            try:
                info = json.loads(open(LOCK).read() or "{}")
            except Exception:
                info = {}
            pid = info.get("pid")
            if pid is not None and not pid_alive(int(pid)):
                event(msg="removing stale lock", lock=info)
                try:
                    os.remove(LOCK)
                except FileNotFoundError:
                    pass
                continue
            if waited % 600 == 0:
                event(msg="waiting for gpu.lock", lock=info)
            time.sleep(20)
            waited += 20


def release_lock():
    try:
        info = json.loads(open(LOCK).read())
        if info.get("pid") == os.getpid() and info.get("owner") == OWNER:
            os.remove(LOCK)
    except FileNotFoundError:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    ap.add_argument("--tasks", nargs="*", default=["thaat", "raga"])
    ap.add_argument("--settings", nargs="*", default=list(SETTINGS))
    ap.add_argument("--seeds", nargs="*", type=int, default=[42, 142, 242])
    a = ap.parse_args()

    jobs = [(t, st, s, k) for s in a.seeds for t in a.tasks for st in a.settings for k in range(N_FOLDS)]
    mon, log = None, None
    if a.device == "cuda":
        log = open(os.path.join(WORK, "gpu_log.csv"), "a")
        mon = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,temperature.gpu,utilization.gpu,memory.used,"
                                "power.draw", "--format=csv,noheader", "-l", "30"], stdout=log,
                               stderr=subprocess.DEVNULL)
    os.makedirs(os.path.join(WORK, "logs"), exist_ok=True)
    try:
        for t, st, s, k in jobs:
            out_dir = os.path.join(WORK, "runs", t, st, f"seed{s}")
            if os.path.exists(os.path.join(out_dir, f"fold{k}_metrics.json")):
                continue
            if a.device == "cuda":
                while True:
                    temp = gpu_temp()[0]
                    if not (temp == temp and temp > 80):
                        break
                    event(msg="waiting for GPU to cool", temp=temp)
                    time.sleep(30)
                acquire_lock()
            lp = os.path.join(WORK, "logs", f"{t}_{st}_seed{s}_fold{k}.log")
            event(msg="start", task=t, setting=st, seed=s, fold=k, device=a.device, temp=gpu_temp()[0])
            t0 = time.time()
            try:
                with open(lp, "w") as lf:
                    r = subprocess.run([sys.executable, os.path.join(HERE, "train_unit.py"), "--task", t,
                                        "--setting", st, "--seed", str(s), "--fold", str(k), "--device", a.device],
                                       stdout=lf, stderr=subprocess.STDOUT,
                                       env={**os.environ, "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"})
            finally:
                if a.device == "cuda":
                    release_lock()
            event(msg="end", task=t, setting=st, seed=s, fold=k, returncode=r.returncode,
                  seconds=round(time.time() - t0, 1))
            if r.returncode != 0:
                sys.exit(f"unit failed: {lp}")
            time.sleep(5)  # gives the other GPU job a chance to take the lock between units
    finally:
        if mon is not None:
            mon.terminate()
            log.close()


if __name__ == "__main__":
    main()
