"""Write results/environment.txt: interpreter, packages, GPU, and SHA-256 of the reference code used."""
import datetime
import glob
import hashlib
import os
import platform
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import REF_CODE, RES, ROOT

import numpy, scipy, sklearn, pandas, torch  # noqa: E401

L = [f"date: {datetime.datetime.now().isoformat(timespec='seconds')}",
     f"python {sys.version}", f"executable {sys.executable}", f"platform {platform.platform()}",
     f"numpy {numpy.__version__} scipy {scipy.__version__} scikit-learn {sklearn.__version__} pandas {pandas.__version__}",
     f"torch {torch.__version__} cuda {torch.version.cuda} cudnn {torch.backends.cudnn.version()}",
     f"gpu {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}"]
try:
    L.append(subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                      "--format=csv"], text=True).strip())
except Exception as e:
    L.append(f"nvidia-smi failed: {e}")
L.append("--- SHA-256 of reference_code/ files used (unchanged)")
for p in sorted(glob.glob(os.path.join(REF_CODE, "**", "*"), recursive=True)):
    if os.path.isfile(p) and "__pycache__" not in p:
        L.append(f"{hashlib.sha256(open(p, 'rb').read()).hexdigest()}  {os.path.relpath(p, ROOT)}")
L.append("--- exp1 SHA256SUMS check")
os.chdir(os.path.join(REF_CODE, "cnn", "exp1"))
for line in open("SHA256SUMS"):
    h, f = line.split()
    f = f.lstrip("*")
    L.append(f"{f}: {'OK' if hashlib.sha256(open(f, 'rb').read()).hexdigest() == h else 'MISMATCH'}")
orig = os.path.join(ROOT, "..", "raag-thaat classification", "03_train.py")
if os.path.exists(orig):
    same = open(orig, "rb").read() == open("03_train.py", "rb").read()
    L.append(f"03_train.py identical to the original in {os.path.abspath(orig)}: {same}")
L.append("--- pip freeze")
L.append(subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True).strip()
         if subprocess.call([sys.executable, "-m", "pip", "--version"], stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL) == 0 else
         subprocess.check_output(["uv", "pip", "freeze", "--python", sys.executable], text=True).strip())
open(os.path.join(RES, "environment.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L[:12]))
