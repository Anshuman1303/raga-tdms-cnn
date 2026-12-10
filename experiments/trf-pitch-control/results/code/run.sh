#!/usr/bin/env bash
# Run one pipeline step inside WSL and append (date | command | exit code | run time | log) to run_log.md.
# Usage: bash results/code/run.sh s01_clips_pitch.py [args...]
PKG="$(cd "$(dirname "$0")/../.." && pwd)"
source ~/envs/trfpitch/bin/activate        # puts the env's ffmpeg (imageio-ffmpeg 0.8.2 build) on PATH
mkdir -p "$PKG/logs"
step="$1"; shift
log="$PKG/logs/${step%.py}_$(echo "$@" | tr ' ' '_').log"
start=$(date -u +"%Y-%m-%d %H:%M:%S UTC"); t0=$(date +%s)
python -u "$PKG/results/code/$step" "$@" 2>&1 | tee "$log"
rc=${PIPESTATUS[0]}
echo "- $start | \`python code/$step $*\` | exit $rc | $(( $(date +%s) - t0 )) s | log: logs/$(basename "$log")" >> "$PKG/results/run_log.md"
exit $rc
