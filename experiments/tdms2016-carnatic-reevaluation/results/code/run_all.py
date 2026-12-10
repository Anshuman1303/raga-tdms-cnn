"""Run the whole TDMS re-evaluation end to end and append the timed command log to run_log.md.

Usage (from any directory):
  <venv python> run_all.py <CMD features root> [<features zip, for provenance hash>]
e.g.
  <TDMS venv>/Scripts/python.exe run_all.py \
      "<COMPMUSIC_HOME>/RagaDataset/Carnatic" \
      "<COMPMUSIC_HOME>/Indian Art Music Raga Recognition Dataset (features).zip"
"""
import datetime as dt
import glob
import hashlib
import json
import os
import platform
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tdms_common as T  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")
data_root = sys.argv[1]
zip_path = sys.argv[2] if len(sys.argv) > 2 else None
py = sys.executable
log = []


def now():
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def run(args, label):
    start, t0 = now(), time.time()
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    r = subprocess.run([py] + args, cwd=HERE, env=env, capture_output=True, text=True, encoding="utf-8")
    secs = time.time() - t0
    log.append((label, "python " + " ".join(f'"{a}"' if " " in a else a for a in args), start, secs, r.returncode))
    sys.stdout.write(r.stdout)
    sys.stderr.write(r.stderr)
    if r.returncode != 0:
        write_log()
        sys.exit(f"step failed: {label}")
    return r


def write_log():
    lines = [f"\n## End-to-end run ({log[0][2] if log else now()})\n",
             f"Runner: `python results/code/run_all.py \"{data_root}\"" + (f" \"{zip_path}\"`" if zip_path else "`"),
             "Caches cleared first (`cache/dist_*.npy`, `cache/predictions_A_gate.csv`, `cache/tdms_raw_counts.npz`).\n",
             "| # | Step | Command (cwd `results/code`) | Started | Run time (s) | Exit |", "|---|---|---|---|---|---|"]
    for i, (label, cmd, start, secs, rc) in enumerate(log, 1):
        lines.append(f"| {i} | {label} | `{cmd}` | {start} | {secs:.1f} | {rc} |")
    with open(os.path.join(T.RESULTS_DIR, "run_log.md"), "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


# fresh start
for p in glob.glob(os.path.join(T.CACHE_DIR, "dist_*.npy")) + [
        os.path.join(T.CACHE_DIR, "predictions_A_gate.csv"), os.path.join(T.CACHE_DIR, "tdms_raw_counts.npz")]:
    if os.path.exists(p):
        os.remove(p)

# environment.txt
freeze = subprocess.run([py, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
with open(os.path.join(T.RESULTS_DIR, "environment.txt"), "w", encoding="utf-8") as f:
    f.write(f"date: {now()}\npython: {sys.version}\nplatform: {platform.platform()} {platform.processor()}\n"
            f"venv: {os.path.dirname(os.path.dirname(py))}\n"
            "adapted from: reference_code/ (the team's Hindustani TDMS run), changes in DEVIATIONS.md\n"
            "reference code (read, ported; not executed):\n"
            "  https://github.com/sankalpg/Library_PythonNew @ 076b521c020c7d0afe7239f457dc9d67074b256d (melodyProcessing/phaseSpaceEmbedding.py)\n"
            "  https://github.com/sankalpg/experiments @ b1e4ac8c82a32640cf61b4b6821cdc779c8206b6 (MotifDiscovery/RagaRecognition/ISMIR_2016)\n"
            f"\npip freeze:\n{freeze}")

# data provenance
if zip_path:
    t0, start = time.time(), now()
    h = hashlib.sha256()
    with open(zip_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    st = os.stat(zip_path)
    rep = os.path.join(os.path.dirname(os.path.abspath(data_root)), "report.txt")
    with open(os.path.join(T.RESULTS_DIR, "data_provenance.txt"), "w", encoding="utf-8") as f:
        f.write(f"file: {zip_path}\nsize_bytes: {st.st_size}\n"
                f"mtime: {dt.datetime.fromtimestamp(st.st_mtime).astimezone().isoformat()}\nsha256: {h.hexdigest()}\n"
                f"RagaDataset/report.txt header: {open(rep, encoding='utf-8').readline().rstrip()}\n")
    log.append(("data provenance (SHA-256 of features zip)", "hashlib.sha256 (in run_all.py)", start, time.time() - t0, 0))

run(["01_build_folds.py", data_root], "folds_cmd.csv + checks")
run(["02_compute_tdms.py", data_root], "TDMS features for 480 recordings")
run(["03_evaluate.py", "gate"], "protocol A = reproduction gate")
gate = json.load(open(os.path.join(T.RESULTS_DIR, "gate_A.json")))
if not gate["pass"]:
    write_log()
    sys.exit("Gate failed: stop and check the reproduction.")
run(["03_evaluate.py", "all"], "protocols A-F, contamination, McNemar")
run(["04_sanity_checks.py", data_root], "port and MKL/MB sanity checks")
run(["05_make_report.py"], "write RESULTS.md")
write_log()
print("done")
