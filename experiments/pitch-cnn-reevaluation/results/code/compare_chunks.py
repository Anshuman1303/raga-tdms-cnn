"""Compare newly built chunks with Experiment 1's chunks (same 01 code) for the
recordings both have. Reports shape agreement and max abs difference.

Usage: python compare_chunks.py <new_dir> <old_dir>
"""
import glob
import os
import sys

import numpy as np

new_dir, old_dir = sys.argv[1], sys.argv[2]
new = {os.path.basename(p)[:-4] for p in glob.glob(os.path.join(new_dir, "*.npy"))}
old = {os.path.basename(p)[:-4] for p in glob.glob(os.path.join(old_dir, "*.npy"))}
common = sorted(new & old)
shape_diff, max_diff, identical = [], 0.0, 0
for m in common:
    a, b = np.load(os.path.join(new_dir, m + ".npy")), np.load(os.path.join(old_dir, m + ".npy"))
    if a.shape != b.shape:
        shape_diff.append((m, a.shape, b.shape))
        continue
    d = float(np.abs(a - b).max()) if a.size else 0.0
    max_diff = max(max_diff, d)
    identical += int(np.array_equal(a, b))
print(f"new {len(new)}, old {len(old)}, common {len(common)}, only-new {len(new - old)}, only-old {len(old - new)}")
print(f"shape mismatches {len(shape_diff)} {shape_diff[:5]}")
print(f"bit-identical {identical}/{len(common) - len(shape_diff)}, max abs diff {max_diff:.3g}")
