"""Shared paths and helpers for the clip-leakage experiment.

Reference code is imported from reference_code/ unchanged (never copied/edited here).
"""
import csv
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RES = os.path.join(ROOT, "results")
WORK = os.path.join(ROOT, "work")
REF_CODE = os.path.join(ROOT, "reference_code")
REF_RES = os.path.join(ROOT, "reference_results")
REF_FOLDS = os.path.join(ROOT, "reference_folds")

DATA_HOME = os.environ.get("COMPMUSIC_HOME", os.path.expanduser(os.path.join("~", "mir_datasets", "compmusic_raga")))
DATA_ROOT = {"hmd": os.path.join(DATA_HOME, "RagaDataset", "Hindustani"),
             "cmd": os.path.join(DATA_HOME, "RagaDataset", "Carnatic")}
TRADITION = {"hmd": "hindustani", "cmd": "carnatic"}
# CNN chunk files built by the pitch-CNN run with 01_extract_features.py (features-only mode); reused
CHUNK_DIR = {ds: os.path.join(ROOT, "..", "pitch-cnn-reevaluation", "work", "features", TRADITION[ds], "pitch")
             for ds in TRADITION}
CHUNK_SEC = 30
DATASETS = ("hmd", "cmd")


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def tdms_module(ds):
    """reference_code/tdms_<ds>/tdms_common.py, imported unchanged."""
    return load_module(os.path.join(REF_CODE, f"tdms_{ds}", "tdms_common.py"), f"tdms_common_{ds}")


def read_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def chunk_meta(ds, mbid):
    with open(os.path.join(CHUNK_DIR[ds], f"{mbid}_meta.json"), encoding="utf-8") as f:
        return json.load(f)
