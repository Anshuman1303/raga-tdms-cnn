# Deviations and choices not fixed in advance

1. **Python environment.** All steps were run in the Python environment of the pitch-CNN and clip-leakage runs (Python 3.12.16, torch 2.11.0+cu128, numpy 2.4.3, scipy 1.18.1, scikit-learn 1.9.1, pandas 3.0.6; `environment.txt`).

2. **Input transform.** The stored surfaces are already compressed (α 0.75), smoothed and L1-normalised, so they were not compressed or normalised again. Two changes were made (`s01_prepare_inputs.py`):
   - (a) *Torus folding, 121 → 120 bins per axis.* Bin 120 (cents 1195–1199) was added to bin 0 (cents 0–4), because they are the two halves of the 10-cent bin centred on Sa. This gives a regular grid on which circular padding and pooling tile the torus exactly.
   - (b) *Square root of 14400 · x.* This is the Hellinger embedding, in which the Bhattacharyya coefficient is a dot product, and it scales values to order 1.

   The stored surfaces were smoothed with `mode='reflect'`, not `wrap`, so the 2-bin smoothing near the Sa boundary is not exactly circular. The folding keeps the mass but does not undo this.

3. **CNN architecture details.** The model starts from arm A's encoder size (4 blocks, 32/64/128/128 channels). Changes:
   - The last pool is 3 × 3 (15 → 5), so that every pool tiles the 120-bin torus.
   - The head is position-aware: a 1 × 1 convolution to 32 channels, flatten 800, then Linear 800 → 128 → C, with dropout. It replaces global average pooling.
   - Four sin/cos coordinate channels are added at the input.

   Parameters: 352,702 (HMD) and 353,992 (CMD), against arm A's 261,342 and 262,632.

4. **Linear baseline** is a single linear softmax layer trained with Adam and the same early-stopping rule as the CNN, with L2 regularisation through Adam's weight decay. It is not an L-BFGS logistic regression. Inputs are standardised per cell with the training clips' mean and sd, with the sd floored at 1e-3.

5. **Setting selection on protocol D only.** Settings were selected on the five protocol-D validation folds, per dataset and model family, and the selected setting was reused for E and F. The E and F validation folds were used only for early stopping. Test results were never used for selection.

6. **Linear grid extended twice.** The first linear grid was weight decay 1e-4, 1e-3 and 1e-2. Its best setting (1e-2) was at the edge, so 1e-1 was added. That was again at the edge, so 1.0 was added. 1e-1 stayed selected on both datasets. The final E and F linear runs were made with 1e-1 before 1.0 was tried. Adding 1.0 did not change the selection, so no run was repeated. Every setting is reported (RESULTS.md, Table 4). Two CNN settings were tried and none was added.

7. **Early stopping on clip macro-F1** over the validation clips with a TDMS (clips without a TDMS have no input). The learning-rate schedule (ReduceLROnPlateau, patience 5, factor 0.5) was taken from arm A. The epoch cap is 100.

8. **BatchNorm.** Running statistics are recomputed as an exact average over the training clips before every evaluation (as arm A's `recalibrate_bn`). They are recomputed once more after the best weights are restored and before the final validation and test predictions.

9. **Late fusion.**
   - It uses TDMS MB only (the stronger TDMS variant) and the selected CNN setting.
   - The TDMS part is a per-rāga minimum-distance score, computed from the stored matrices: the minimum over the reference clips of each rāga.
   - On validation clips the TDMS reference is the three training folds of the corresponding test fold. On test clips it is the four non-test folds, as in the TDMS baseline. The fusion's TDMS part at test time therefore uses the validation fold as reference, while the CNN does not train on it.
   - The CNN's validation probabilities come from the same validation clips used for its early stopping. They are therefore slightly optimistic, which may push w towards the CNN.
   - (w, β) was chosen separately for each dataset × protocol on validation macro-F1.

10. **Step 0 (E and F) and the fusion distances** were computed from the matrices with the same shortlist-plus-ported-function rule as the clip-leakage run's protocol TD. Protocol D was recomputed with the same code and asserted equal to the published TD predictions for every clip before the E and F results were used.

11. **Metric check tolerance.** The protocol D metrics (clip accuracy, macro-F1, vote accuracy, accuracy over clips with a TDMS) differ from the published TD rows by at most 1.4e-14, from floating-point summation order. The check uses a 1e-9 limit (`td_metric_check.txt`). The per-clip predictions are identical.

12. **p-values below double precision.** The exact McNemar p-values for several comparisons underflow to 0 in `scipy.stats.binomtest`. The CSVs store 0.0, and RESULTS.md prints "< 1e-300".

13. **Load limits.** Each process used a GPU memory cap of 0.45 (not 0.6), because another job had been using the GPU just before these runs started. It also used 4 CPU threads, cuDNN autotuning off and a 10 ms pause after every training step. These limits change speed only. No other GPU job ran during the runs (the earlier job ended at 16:43; these runs started at 16:49).

14. **Single seed** (42), as specified. cuDNN determinism was not enforced, so re-runs are not bit-identical.

15. **File name.** `mcnemar_vs_tdms.csv` also holds the fusion-vs-TDMS-CNN tests (`vs` = TDMS-CNN).
