#!/usr/bin/env bash
# Usage (inside WSL Ubuntu): bash run.sh <script.py> [args...]
# Activates the env, runs the step, and appends command + start + run time to results/run_log.md.
set -o pipefail
CODE="$(cd "$(dirname "$0")" && pwd)"
RES="$(dirname "$CODE")"
source ~/envs/trf/bin/activate
export KAGGLE_CONFIG_DIR="${KAGGLE_CONFIG_DIR:-$HOME/.kaggle}"
export TF_CPP_MIN_LOG_LEVEL=2
export CUDA_CACHE_MAXSIZE=4294967296
export PYTHONHASHSEED=42
LOGDIR="${TRF_WORK:-$(dirname "$RES")/work}/logs"
mkdir -p "$LOGDIR"
name="$(basename "$1" .py)_$(echo "${@:2}" | tr ' /' '__')"
start=$(date -u +%s); start_h=$(date "+%Y-%m-%d %H:%M:%S %Z")
python -u "$CODE/$1" "${@:2}" 2>&1 | tee "$LOGDIR/${name}.log"
rc=$?
end=$(date -u +%s)
printf -- "- %s | \`python code/%s\` | exit %s | %s s | log: work/logs/%s.log\n" \
  "$start_h" "$*" "$rc" "$((end-start))" "$name" >> "$RES/run_log.md"
exit $rc
