# Model card

**Use:** rank light curves for further review. It does not confirm or rule out planets.

**Architecture:** input 3197×1; Conv1D(8, 11), Conv1D(16, 11), Conv1D(32, 7), each with max pooling 4;
Conv1D(64, 5); global max + global average pooling; Dense 32 ReLU; Dropout 0.4; sigmoid.
Input is preprocessed flux, clipped below at -20 and divided by 5.

**Training:** 25 epochs × 60 steps, batch 64, half hosts and half others (true prevalence 0.73%),
no class weights, augmentation: time shift, reversal, Gaussian noise. Seed 42, Colab T4.

**Out-of-fold results** (`python -m src.report_oof`): pooled PR-AUC 0.442 (95% 0.319 to 0.616),
ROC-AUC 0.979, TP 20, FP 19, FN 17, TN 5031. Brier 0.0091 against 0.0072 for a constant
prevalence prediction: **scores are not calibrated probabilities**.

**Test (recorded, not independently reproduced):** PR-AUC 0.420, TP 4, FP 9, FN 1, TN 556.

**Unverified:** the training data hash, code revision and hardware of the saved checkpoint were not
recorded at training time.
