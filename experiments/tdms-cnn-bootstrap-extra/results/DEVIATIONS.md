# Choices not fixed in advance

1. **Artist clusters are not stratified by rāga.** Resampling by artist within rāga would need every artist to have one rāga. Most artists sing several (HMD: 56 artists, median 3 rāgas each, up to 16; CMD: 64 artists), so the artist-clustered bootstrap draws artists with replacement from all artists of the dataset (`bootstrap_accuracy` with a single stratum). The number of recordings and clips per rāga therefore varies between draws. These intervals are wider than the recording-clustered ones, as expected.

2. **Artist = lead artist** (`artist_id` in the fold files), the grouping used to build protocol F. Accompanists are not considered.

3. **All test folds pooled.** As in `experiments/tdms-cnn-bootstrap/results/`, every recording is tested once per protocol and the folds are pooled; a draw resamples artists (or recordings) across folds.

4. **Clip k-NN** is the validation-selected setting (`selection == "best (validation)"`, MB distance, k = 25 for HMD and 15 for CMD). Clips without a TDMS count as incorrect for every method, as in the reported accuracies.

5. **Seed mean.** Three-seed models (TDMS-CNN, linear softmax, 1-D linear softmax) use the clip correctness averaged over seeds 42, 142 and 242. The intervals cover the sampling of test recordings (or artists), not seed-to-seed training variation.

6. **Extra rows.** Besides the requested comparisons, the tables also hold the recording-clustered TDMS-CNN − clip k-NN and TDMS-CNN − clip 1-NN rows (reproduction checks), artist-clustered versions of the three steps of the gain breakdown, D − E drops, drops of clip k-NN, and the same-model comparison of the linear softmax on the 2-D surface against the linear softmax on the 1-D TDMS marginal (recording-clustered).

7. **Environment.** Python 3.15.2, numpy 2.5.4, pandas 3.1.1, scipy 1.18.1, CPU only; run time about 10 s.
