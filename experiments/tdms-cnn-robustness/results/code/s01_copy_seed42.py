"""Copy the pilot's seed-42 runs of the selected settings (TDMS-CNN cnn_wd1e-4_do0.3, linear lin_wd1e-1;
protocols D, E, F; HMD and CMD) into work/runs, unchanged. These are the seed-42 results of the full model;
they are not re-run. Checks that every copied file is byte-identical to its source.
"""
import filecmp
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATASETS, PILOT_WORK, PROTOCOLS, SEL, run_dir


def main():
    n = 0
    for ds in DATASETS:
        for p in PROTOCOLS:
            for st in SEL.values():
                src = os.path.join(PILOT_WORK, "runs", ds, p, st, "seed42")
                dst = run_dir(ds, p, st, 42)
                os.makedirs(dst, exist_ok=True)
                for k in range(5):
                    for f in (f"fold{k}.npz", f"fold{k}_history.json", f"fold{k}_metrics.json"):
                        s, d = os.path.join(src, f), os.path.join(dst, f)
                        assert os.path.exists(s), s
                        shutil.copy2(s, d)
                        assert filecmp.cmp(s, d, shallow=False)
                        n += 1
    print(f"copied {n} files")


if __name__ == "__main__":
    main()
