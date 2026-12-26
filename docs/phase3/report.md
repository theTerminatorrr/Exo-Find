# Phase 3 report (interim: Phase 3 is NOT complete)

## Preprocessing definition
For each star x with length 3197:
1. d = x - running median of x (window 101, reflected edges).
2. m = median(d); s = max(1.4826 * median|d - m|, 0.1 * std(d)) + 1e-8.
3. d = min(d, m + 3s). Dips are not clipped.
4. z = (d - m) / s.

Nothing is fitted across stars, so no train statistics reach validation or test.
No observation is deleted or filled.

## Experiments (training data unless stated)
**Shuffle test.** Question: does the CNN use time order? Five stratified folds (split seed 42),
model seeds 42, 1, 2, CPU. Outputs in `reports/phase3/diagnostic/`.

| Model seed | Fold mean | Pooled | Shuffled fold mean | Shuffled pooled |
|---|---|---|---|---|
| 42 | 0.531 | 0.467 | 0.006 | 0.006 |
| 1 | 0.502 | 0.458 | 0.007 | 0.007 |
| 2 | 0.405 | 0.335 | 0.010 | 0.007 |

Interpretation: the score depends on time order. This does not prove transit detection, because
shuffling also destroys smoothness and any other temporal difference between classes.

**Dip preservation.** Synthetic Gaussian noise with one box dip of depth 6 sigma;
`reports/phase3/dip_preservation.csv`. Long dips are attenuated at window 101. Wider windows keep
them, but their effect on noise removal and classification is untested. Box dips on white noise
are a simplification.

**Median artifact.** Test counts computed from the raw test file; train counts from the earlier
WP3.1 record `legacy/WP3.1/WP31-20261224T134230112880Z/sample_quality.csv`.

**Integrity.** `test.npz` regenerates from `exoTest.csv`; no exact duplicate rows within processed
train, or between processed train and test. `train.npz` was not regenerated (raw train unavailable).

SHA256 (first 16): exoTest.csv 0b9f9aabcaf4058f, train.npz 973affa923a9313c,
test.npz e8a88ceb6367a032, model.keras 7bc6fc9285c9505f, oof.npz f303e39c79810229.

## Decision log (2026-12-26)
- `Exo-Find` is the working repository (researcher approved the proposed changes).
- Preprocessing values left unchanged: no evidence yet for better ones.
- Saved model and threshold left unchanged; the test set was not used to choose anything.

## Completion criteria
| Criterion | Status |
|---|---|
| Audit | Done |
| Data quality and cleaning write-up | Partial (earlier records in `legacy/`) |
| Raw data unchanged | Yes |
| Normalization investigation | Partial (earlier results in `legacy/WP3.3`, no written decision) |
| Detrending validation | Partial (synthetic only) |
| Sequence representation | Full 3197 points; no segmentation tested |
| Feature engineering | Implemented and tested; redundancy not analysed |
| Leakage checks | Per-star transform; no star IDs, so grouping unchecked |
| Test isolation | Not met: labels used in earlier analysis |
| Reproducibility | Partial: versions pinned; training not bit-identical across machines |
| Tests | 8 unit tests pass; no end-to-end training test |

## Open items and Phase 4 handover
1. Run `python -m src.prepare_data` on the real training file and check the manifest.
2. Compare windows 101, 201, 401 by training-fold cross-validation over several seeds.
3. Test dip preservation on real non-host training curves.
4. Probe other preparation traces, or obtain uniformly processed light curves from MAST.
5. Report every CNN result with several seeds.

## Risks
| Risk | Mitigation |
|---|---|
| Class-dependent preparation | Report it; use the median rule as a baseline; seek uniform data |
| 37 training hosts | Several seeds, intervals, pooled predictions |
| Detrending removes long transits | Window comparison |
| Test set reuse | No choices from test results; independent data for final claims |
