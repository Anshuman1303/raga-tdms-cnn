"""Write results/environment.txt: versions, hardware, and SHA-256 of the reference code files used."""
import hashlib
import os
import platform
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PKG, RES

import essentia
import numpy
import pandas
import pydub  # noqa: F401
import scipy
import sklearn


def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


lines = [
    f"python: {platform.python_version()}",
    f"essentia: {essentia.__version__}",
    f"numpy: {numpy.__version__}",
    f"scipy: {scipy.__version__}",
    f"pandas: {pandas.__version__}",
    f"scikit-learn: {sklearn.__version__}",
    f"ffmpeg: {sh('ffmpeg -version').splitlines()[0]}",
    f"cpu: {sh('lscpu | grep \"Model name\" | cut -d: -f2').strip()}",
    f"os: {platform.platform()}",
    "",
    "# reference code used unchanged (SHA-256)",
]
for rel in ("reference_code/tdms/tdms_common.py", "reference_code/majumder/s02_images.py",
            "reference_code/majumder/splits.py", "reference_code/majumder/s01_sample_download.py",
            "reference_results/majumder/song_list.csv", "reference_results/majumder/predictions_clips.csv",
            "reference_results/majumder/summary.csv"):
    lines.append(f"{rel}: {sha(os.path.join(PKG, rel))}")
lines += ["", "# pip freeze", sh(f"{sys.executable} -m pip freeze 2>/dev/null || uv pip freeze -p {sys.executable}")]
open(os.path.join(RES, "environment.txt"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines[:12]))
