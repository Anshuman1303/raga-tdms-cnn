#!/bin/sh
# Full pipeline. Run from the repository root:
#   COMPMUSIC_HOME=<folder that holds RagaDataset/> sh experiments/tdms-cnn-composition/results/code/run_all.sh
# The dataset index files are read from $COMPMUSIC_HOME/RagaDataset/<Hindustani|Carnatic>/_info_/ (override the
# RagaDataset folder with DATA=...). Set OFFLINE=1 to rebuild from the stored extract
# experiments/tdms-cnn-composition/results/musicbrainz/musicbrainz_extract.json instead of querying MusicBrainz
# (no network access needed). Outputs are written to experiments/tdms-cnn-composition/work/out/; compare them
# with the files in experiments/tdms-cnn-composition/results/.
set -e
PY=${PY:-python}
DATA=${DATA:-${COMPMUSIC_HOME:-$HOME/mir_datasets/compmusic_raga}/RagaDataset}
E=experiments/tdms-cnn-composition
C=$E/results/code
OUT=$E/work/out
mkdir -p "$OUT"
if [ -z "$OFFLINE" ]; then
  $PY -I $C/c01_fetch_musicbrainz.py --data-root "$DATA" --cache "$E/work/mb_cache"
  $PY -I $C/c02_build_works.py --data-root "$DATA" --cache "$E/work/mb_cache" --out "$OUT"
else
  $PY -I $C/c02_build_works.py --data-root "$DATA" \
      --extract $E/results/musicbrainz/musicbrainz_extract.json --out "$OUT"
fi
$PY -I $C/c03_overlap_accuracy.py --works "$OUT/recording_works.csv" --folds-dir folds \
    --clips experiments/tdms-cnn-robustness/results/predictions_clips.csv.gz \
    --recs experiments/tdms-cnn-robustness/results/predictions_recordings.csv \
    --tdms experiments/tdms-cnn-pilot/results/predictions_tdms.csv \
    --equivalences $C/manual_equivalences.csv --out "$OUT"
$PY -I $C/c05_same_artist_pairs.py --works "$OUT/recording_works.csv" \
    --extract "$OUT/musicbrainz_extract.json" --equivalences $C/manual_equivalences.csv --out "$OUT"
$PY -I $C/c04_tables.py --res "$OUT" > "$OUT/tables.md"
