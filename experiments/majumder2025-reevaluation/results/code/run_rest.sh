#!/usr/bin/env bash
# After checks 1-3 pass on S4 rotation 0: S4 rotations 1-4, S3 rotations 0-4, checks again (check 3 on all
# image files on disk), then the summary. Render and training run strictly one after another (RAM).
# Stops at the first failing step.
set -e
C="$(cd "$(dirname "$0")" && pwd)"
for k in 1 2 3 4; do
  bash "$C/run.sh" s02_images.py S4 $k
  bash "$C/run.sh" s04_protocol_S.py S4 $k
done
for k in 0 1 2 3 4; do
  bash "$C/run.sh" s02_images.py S3 $k
  bash "$C/run.sh" s04_protocol_S.py S3 $k
done
bash "$C/run.sh" s05_checks.py
bash "$C/run.sh" s07_summarize.py
