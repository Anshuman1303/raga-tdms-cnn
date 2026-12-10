"""Run protocol NC, unattended:

 1. HMD seed 42, 2. CMD seed 42,
 3. HMD seeds 142 and 242 only if the measured estimate (2 x HMD seed-42 NC training time) <= 3 h.

Each run is a separate run_armA_NC.py process; logs in work/logs/, events appended to
results/nc_driver_events.jsonl (used for run_log.md). Completed runs are skipped on restart.
"""
import datetime
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RES = os.path.join(ROOT, "results")
RUNS = os.path.join(ROOT, "work", "runs")
LOGS = os.path.join(ROOT, "work", "logs")
PY = sys.executable
BUDGET_H = 3.0


def event(**kw):
    kw["time"] = datetime.datetime.now().isoformat(timespec="seconds")
    with open(os.path.join(RES, "nc_driver_events.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(kw) + "\n")
    print("DRIVER " + " ".join(f"{k}={v}" for k, v in kw.items()), flush=True)


def run_dir(ds, seed):
    return os.path.join(RUNS, ds, "NC", f"seed{seed}")


def complete(ds, seed):
    return all(os.path.exists(os.path.join(run_dir(ds, seed), f"fold{k}_metrics.json")) for k in range(5))


def run(ds, seed):
    if complete(ds, seed):
        event(step="skip-complete", dataset=ds, seed=seed)
        return
    os.makedirs(LOGS, exist_ok=True)
    log = os.path.join(LOGS, f"{ds}_NC_seed{seed}.log")
    cmd = [PY, "-u", os.path.join(HERE, "run_armA_NC.py"), "--dataset", ds, "--protocol", "NC", "--seed", str(seed)]
    event(step="start", dataset=ds, seed=seed, cmd=" ".join(cmd))
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as f:
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=HERE,
                             env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    if rc != 0 or not complete(ds, seed):
        event(step="ERROR", dataset=ds, seed=seed, returncode=rc, log=log)
        sys.exit(1)
    event(step="done", dataset=ds, seed=seed, seconds=round(time.time() - t0, 1))


def fold_seconds(ds, seed):
    with open(os.path.join(run_dir(ds, seed), "run_info.json"), encoding="utf-8") as f:
        return sum(json.load(f)["fold_seconds"].values())


def main():
    event(step="driver-start", python=PY)
    run("hmd", 42)
    hmd_s = fold_seconds("hmd", 42)
    est_h = 2 * hmd_s / 3600
    decision = "run" if est_h <= BUDGET_H else "skip"
    event(step="extra-seed-estimate", hmd_seed42_fold_seconds=round(hmd_s), estimate_hours=round(est_h, 2),
          budget_hours=BUDGET_H, decision=decision)
    run("cmd", 42)
    if decision == "run":
        for s in (142, 242):
            run("hmd", s)
    event(step="ALL-DONE")


if __name__ == "__main__":
    main()
