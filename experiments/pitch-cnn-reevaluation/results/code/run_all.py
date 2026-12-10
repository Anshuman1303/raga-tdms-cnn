"""Run the whole sequence, unattended:

 1. HMD seed 42: D, E, F
 2. sanity gate: HMD D pooled recording accuracy >= 70.0 %, else stop
 3. CMD seed 42: D, E, F
 4. extra HMD seeds 142, 242 (D, E, F) only if 2 x measured HMD seed-42 time <= 6 h
 5. aggregate.py

Each run is a separate run_armA.py process; its log goes to results/logs/.
Completed runs (5 fold metrics present) are skipped, so the driver can be
restarted after an interruption. Status lines start with "DRIVER".
Events are appended to results/driver_events.jsonl (used for run_log.md).

Usage: python run_all.py
"""
import datetime
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RES = os.path.join(ROOT, "results")
RUNS = os.path.join(ROOT, "work", "runs")
LOGS = os.path.join(RES, "logs")
PY = sys.executable
PRIMARY, EXTRA = 42, (142, 242)
GATE = 70.0
EXTRA_BUDGET_H = 6.0


def now():
    return datetime.datetime.now().isoformat(timespec="seconds")


def event(**kw):
    kw["time"] = now()
    with open(os.path.join(RES, "driver_events.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(kw) + "\n")
    print("DRIVER " + " ".join(f"{k}={v}" for k, v in kw.items()), flush=True)


def run_dir(ds, proto, seed):
    return os.path.join(RUNS, ds, proto, f"seed{seed}")


def complete(ds, proto, seed):
    return all(os.path.exists(os.path.join(run_dir(ds, proto, seed), f"fold{k}_metrics.json")) for k in range(5))


def run(ds, proto, seed):
    if complete(ds, proto, seed):
        event(step="skip-complete", dataset=ds, protocol=proto, seed=seed)
        return None
    os.makedirs(LOGS, exist_ok=True)
    log = os.path.join(LOGS, f"{ds}_{proto}_seed{seed}.log")
    cmd = [PY, "-u", os.path.join(HERE, "run_armA.py"), "--dataset", ds, "--protocol", proto, "--seed", str(seed)]
    event(step="start", dataset=ds, protocol=proto, seed=seed, cmd=" ".join(cmd))
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as f:
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=HERE,
                             env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    dt = time.time() - t0
    if rc != 0 or not complete(ds, proto, seed):
        event(step="ERROR", dataset=ds, protocol=proto, seed=seed, returncode=rc, log=log)
        sys.exit(1)
    event(step="done", dataset=ds, protocol=proto, seed=seed, seconds=round(dt, 1),
          pooled_acc=round(pooled_acc(ds, proto, seed), 2))
    return dt


def pooled_acc(ds, proto, seed):
    n = c = 0
    for k in range(5):
        with open(os.path.join(run_dir(ds, proto, seed), f"fold{k}_recordings.csv"), encoding="utf-8") as f:
            next(f)
            for line in f:
                _, t, p = line.strip().split(",")
                n += 1
                c += int(t == p)
    return 100 * c / n


def run_seconds(ds, proto, seed):
    with open(os.path.join(run_dir(ds, proto, seed), "run_info.json"), encoding="utf-8") as f:
        return sum(json.load(f)["fold_seconds"].values())


def main():
    event(step="driver-start", python=PY)
    for p in "DEF":
        run("hmd", p, PRIMARY)

    gate = pooled_acc("hmd", "D", PRIMARY)
    if gate < GATE:
        event(step="GATE-FAILED", hmd_D_pooled_acc=round(gate, 2), threshold=GATE)
        sys.exit(2)
    event(step="gate-passed", hmd_D_pooled_acc=round(gate, 2), threshold=GATE)

    hmd_s = sum(run_seconds("hmd", p, PRIMARY) for p in "DEF")
    est_h = 2 * hmd_s / 3600
    run_extra = est_h <= EXTRA_BUDGET_H
    event(step="extra-seed-estimate", hmd_seed42_fold_seconds=round(hmd_s), estimate_hours=round(est_h, 2),
          budget_hours=EXTRA_BUDGET_H, decision="run" if run_extra else "skip")

    for p in "DEF":
        run("cmd", p, PRIMARY)

    if run_extra:
        for s in EXTRA:
            for p in "DEF":
                run("hmd", p, s)

    rc = subprocess.call([PY, os.path.join(HERE, "aggregate.py")], cwd=HERE)
    event(step="aggregate", returncode=rc)
    event(step="ALL-DONE" if rc == 0 else "ERROR-aggregate")
    sys.exit(rc)


if __name__ == "__main__":
    main()
