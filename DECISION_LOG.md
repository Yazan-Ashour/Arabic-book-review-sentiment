## D1. Dataset: LABR (3-class sentiment)

**Evidence:** `results/metrics/dataset_pilot.json` (TF-IDF word+char + LR, 20k stratified sample, 80/20, seed 42)

| Dataset | Classes | Samples after dedupe | Imbalance | Macro-F1 |
|---|---|---|---|---|
| SANAD | 7 | 63,985 | 1.57 | 0.974 |
| HARD | 3 | 399,179 | 5.14 | 0.785 |
| LABR | 3 | 59,900 | 5.14 | 0.578 |

**Decision:** LABR. SANAD fails the headroom rule (macro-F1 >= 0.95), so fine-tuning gains would be too small to measure. HARD has headroom, but it would be capped to about 60k rows to fit the compute budget, so LABR gives the same size with no subsampling and the lowest baseline.
**Known risk:** label noise in the neutral class (3-star reviews, quoted passages), which limits the achievable score. It is analysed in the error analysis.

## D2. Preprocessing level for the TF-IDF baseline: full

**Evidence:** `results/metrics/labr_baseline_preprocessing_ablation.json` (LR, C=1, balanced, validation set)

| Level | Accuracy | Macro-F1 |
|---|---|---|
| full | 0.6923 | 0.5863 |
| light | 0.6885 | 0.5810 |
| raw | 0.6880 | 0.5799 |

**Decision:** full. The total spread is 0.006, within validation noise (neutral class n=1,164), so the levels are effectively tied and the task-sheet cleaning is kept. Transformer preprocessing is decided separately (D5).

## D3. Baseline model: Linear SVM (C=0.1, class_weight=balanced)

**Evidence:** `results/metrics/labr_baseline_trials.csv` (24 trials, two-stage grid on validation)

**Result:** validation macro-F1 0.593, accuracy 0.731, per-class F1 negative 0.573 / neutral 0.355 / positive 0.851, fit time 5 s.
**Findings:** all top-10 configurations use balanced class weights; word and char n-gram settings change macro-F1 by at most about 0.002; top configurations differ by less than validation noise, so C is not finely tuned.
**Limitation:** the search is staged (features first, classifier second), so it ignores interactions between them.

## D5. Preprocessing level for transformers: light (all three models)

**Evidence:** `results/metrics/labr_<model>_preprocessing.csv` (25% of train, 2 epochs, 2 seeds, validation macro-F1)

| Model | light | raw | full |
|---|---|---|---|
| AraBERT | 0.6277 | 0.6235 | 0.6188 |
| CAMeLBERT | 0.6003 | 0.6032 | 0.6040 |
| MARBERT | 0.6305 | 0.6260 | 0.6272 |

**Decision:** light. It is best for AraBERT and MARBERT and tied for CAMeLBERT (spread 0.004, seed std about 0.007). Full cleaning is last for AraBERT, which fits normalization removing letter distinctions in the pretrained vocabulary. Light removes URLs, mentions, diacritics and tatweel as the task requires. The baseline keeps full cleaning (D2), since sparse n-grams profit from merging letter variants.
**Limitation:** differences are small relative to seed noise, so only AraBERT's full-vs-light gap is clear-cut.

## D6. Class-weight exponent alpha: 0.5 (all three models)

**Evidence:** `results/metrics/labr_<model>_alpha.csv`, weights w_c = (n_max / n_c)^alpha, 25% of train, 2 epochs, 2 seeds

| Alpha | AraBERT | CAMeLBERT | MARBERT |
|---|---|---|---|
| 0.00 | 0.5980 | 0.5880 | 0.6092 |
| 0.25 | 0.6183 | 0.5973 | 0.6206 |
| 0.50 | **0.6260** | 0.6006 | **0.6310** |
| 0.75 | 0.6230 | **0.6042** | 0.6261 |
| 1.00 | 0.6145 | 0.5959 | 0.6208 |

**Decision:** 0.5 for all models. It wins for AraBERT and MARBERT. For CAMeLBERT, 0.75 leads by 0.0036, below its seed noise, so the smaller alpha is taken. No weighting (alpha 0) is clearly worst, and full inverse-frequency weighting (alpha 1) over-corrects.
**Trade-off:** higher alpha lowers accuracy (AraBERT: 0.751 at alpha 0, 0.696 at alpha 1) while raising minority recall, so selection is by macro-F1.

## D7. Learning rate and batch size: 2e-5, batch 16 (AraBERT search, reused)

**Evidence:** `results/metrics/labr_arabert_halving_all_rounds.csv` (successive halving, 8 candidates)

| Round | Data / epochs | Kept | Best validation macro-F1 |
|---|---|---|---|
| 1 | 25% / 1 | 4 of 8 | 0.6159 (3e-5, bs16) |
| 2 | 60% / 2 | 2 of 4 | 0.6447 (2e-5, bs16) |
| 3 | 100% / 3 | winner | 0.6558 (2e-5, bs16) vs 0.6494 (3e-5, bs32) |

**Decision:** learning rate 2e-5, batch size 16, warmup 10%, weight decay 0.01. Batch 16 beat batch 32 in every later round. The setting was reused for CAMeLBERT and MARBERT without their own search.
**Limitation:** single seed per candidate, and the final round compares two configurations that differ in both learning rate and batch size.

## D9. Test evaluation (single use of the test set)

**Evidence:** `results/metrics/labr_test_results.json`, `labr_test_summary.csv`, `labr_pairwise_bootstrap.json`, `labr_cost_table.csv`, confusion matrices in `results/figures/`

| Model | Test macro-F1 | Gain over baseline (95% CI) |
|---|---|---|
| Baseline | 0.598 | - |
| AraBERT | 0.641 | +0.043 (0.028 to 0.059) |
| CAMeLBERT | 0.629 | +0.031 (0.015 to 0.047) |
| MARBERT | 0.646 | +0.048 (0.032 to 0.065) |

**Findings:** all transformers beat the baseline (paired bootstrap, 1,000 resamples, CIs exclude 0). Gains come from the neutral class (F1 0.372 to 0.42-0.45) and negative class (0.571 to 0.61-0.64); positive F1 is flat. MARBERT vs AraBERT is a tie (+0.005, CI -0.010 to +0.020); both beat CAMeLBERT by about 0.012-0.017 (borderline, p 0.015-0.018 one-sided).
**Limitation:** one saved seed (42) per model, so rankings between close models are not established.

## D10. Best model: MARBERT

**Selection basis (validation and cost, not test):** highest validation macro-F1 for the saved checkpoint (0.654), tied best 3-seed validation mean (0.649), lowest seed std (0.0013), fastest training (1275 s) and CPU inference (60.9 ms).
**Cost of fine-tuning vs baseline:** about 27-30x latency, about 100x lower throughput, 15-22x size for +0.04 to +0.05 macro-F1.

## D11. Error analysis (MARBERT, test set)

**Evidence:** `results/error_analysis/labr_marbert_error_sample.csv`, `labr_marbert_error_summary.json`, `labr_marbert_tag_counts.csv`

**All errors:** 1,473 of 5,990 test reviews (24.6%). 89% involve the neutral class (neutral->positive 537, positive->neutral 423, negative->neutral 218, neutral->negative 131); direct negative/positive flips are 11%. 64% of errors have confidence of at least 0.9.

**Sample:** 34 errors (10 highest-confidence plus 24 stratified by error type), tagged manually by one annotator.

| Tag | Stratified | Top-confidence | Total |
|---|---|---|---|
| label_noise | 15 | 9 | 24 |
| ambiguous | 4 | 1 | 5 |
| model_error | 4 | 0 | 4 |
| other | 1 | 0 | 1 |
| dialect / very_short / sarcasm_negation | 0 | 0 | 0 |

**Findings:** the most confident errors are almost all label problems (star rating disagrees with the text). Dialect and short text are not over-represented in errors. If six borderline rows are reclassified as ambiguous, label problems fall to 53% of the sample (46% of the stratified rows).
**Limitations:** single annotator; the top-confidence rows are enriched for label noise by design, so the sample cannot be extrapolated to a share of all errors; official test labels were not changed.