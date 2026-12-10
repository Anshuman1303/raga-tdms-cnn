"""Step 1: build folds_cmd.csv and the dataset counts.

Usage: python 01_build_folds.py <CMD features root, e.g. E:/.../RagaDataset/Carnatic>
"""
import json
import os
import sys

import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from tdms_common import RESULTS_DIR, SEED, load_index

data_root = sys.argv[1]
df = load_index(data_root)  # sorted by MBID ascending

counts = {
    "n_recordings": int(len(df)),
    "n_ragas": int(df.raga_id.nunique()),
    "recordings_per_raga": sorted(set(int(c) for c in df.raga_id.value_counts())),
    "n_albums": int(df.album_id.nunique()),
    "n_artists": int(df.artist_id.nunique()),
    "n_album_folder_names_alone": int(df.album_id.str.split("/").str[1].nunique()),
}
print(counts)
# CMD: 480 recordings, 40 ragas, 12 per raga. Albums and artists are not known
# in advance, so they are reported (dataset_check.json), not asserted.
expected = {"n_recordings": 480, "n_ragas": 40, "recordings_per_raga": [12]}
for k, v in expected.items():
    if counts[k] != v:
        sys.exit(f"STOP: {k} = {counts[k]}, expected {v}. Check the data before going further.")

y = df.raga_id.values
X = df[["mbid"]].values
splitters = {
    "fold_recording": (StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED), None),
    "fold_album": (StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED), df.album_id.values),
    "fold_artist": (StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED), df.artist_id.values),
}
for col, (spl, groups) in splitters.items():
    df[col] = -1
    for k, (_, te) in enumerate(spl.split(X, y, groups)):
        df.loc[df.index[te], col] = k

out = df[["mbid", "raga_id", "raga_name", "album_id", "artist_id",
          "fold_recording", "fold_album", "fold_artist"]]

# Checks
checks = {}
checks["every_recording_once"] = bool(out.mbid.is_unique and len(out) == expected["n_recordings"])
checks["all_folds_assigned"] = bool((out[["fold_recording", "fold_album", "fold_artist"]] >= 0).all().all())
checks["album_in_one_fold_album"] = bool((out.groupby("album_id").fold_album.nunique() == 1).all())
checks["artist_in_one_fold_artist"] = bool((out.groupby("artist_id").fold_artist.nunique() == 1).all())
print(checks)
assert all(checks.values()), checks

out.to_csv(os.path.join(RESULTS_DIR, "folds_cmd.csv"), index=False, encoding="utf-8")

# Fold composition, for the report
comp = []
for col in ["fold_recording", "fold_album", "fold_artist"]:
    for k in range(5):
        sub = out[out[col] == k]
        comp.append({"fold_column": col, "fold": k, "n_test": len(sub),
                     "n_ragas_in_fold": sub.raga_id.nunique()})
pd.DataFrame(comp).to_csv(os.path.join(RESULTS_DIR, "fold_sizes.csv"), index=False)

json.dump({"counts": counts, "checks": checks, "sklearn_version": sklearn.__version__,
           "data_root": os.path.abspath(data_root)},
          open(os.path.join(RESULTS_DIR, "dataset_check.json"), "w"), indent=2)
print("sklearn", sklearn.__version__, "-> folds_cmd.csv written")
