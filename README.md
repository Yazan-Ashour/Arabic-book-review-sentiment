# Arabic Sentiment Classification on LABR: TF-IDF Baseline vs Fine-tuned Transformers

Three class sentiment classification (negative / neutral / positive) of Arabic book reviews. A classical TF-IDF + Linear SVM baseline is compared with three fine tuned Arabic transformers (AraBERT, CAMeLBERT, MARBERT) on accuracy, macro-F1 and cost. Every design choice was selected on the validation set and is logged with its evidence in [DECISION_LOG.md](DECISION_LOG.md). The test set was used once, after all choices were fixed.

**Headline result (test set, 5,990 reviews):** fine tuning improves macro-F1 from 0.598 (baseline) to 0.629-0.646, mostly through the neutral and negative classes. Accuracy changes much less (baseline 0.735; MARBERT 0.754, CAMeLBERT 0.737, AraBERT 0.727). The macro-F1 gains are statistically significant and cost roughly 26-30x the CPU latency. MARBERT is the best model, tied with AraBERT within noise. About half or more of the inspected errors are star-rating labels that disagree with the review text.

## 1. Project structure

```
arabic-clf-starter/
├── src/                      # all code (config, data, preprocessing, baseline, finetune, evaluate, predict, ...)
├── notebooks/                # 01 pilot+EDA, 02 baseline, 03 fine-tuning (GPU), 04 evaluation, 05 inference tests
├── data/
│   ├── raw/                  # downloaded LABR file (not included)
│   └── splits/labr/          # train.csv, validation.csv, test.csv, split_summary.json
├── models/                   # baseline/ (joblib) and arabert/, camelbert/, marbert/ (download, see section 6)
├── results/
│   ├── metrics/              # JSON/CSV: searches, final runs, test results, cost table, calibration
│   ├── figures/              # EDA plots, loss curves, confusion matrices
│   ├── predictions/          # saved test predictions
│   ├── error_analysis/       # tagged error sample and summary
│   └── retrain/              # validation records of the saved checkpoints (see section 5)
├── app.py                    # Streamlit demo
├── DECISION_LOG.md           # every decision with its evidence
├── requirements.txt
└── README.md
```

## 2. Setup

Tested with Python 3.11 on Windows (CPU inference) and on Kaggle/Colab T4 GPUs (training).

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m src.download_labr
python -m src.make_splits --dataset labr
```

- `make_splits` recreates the exact split files with seed 42, so the CSVs in `data/splits/labr/` can be regenerated.
- Fine-tuning needs a GPU. Notebook `03_finetune.ipynb` and `src/finetune.py` were run on a Kaggle NVIDIA T4 (one GPU used, `CUDA_VISIBLE_DEVICES=0`, fp16) with `pip install "transformers>=4.46,<5" datasets accelerate`.
- To run inference or the evaluation notebook, download the trained models (section 6) and extract each zip into `models/<name>/`.
- Run notebooks from the project root, or keep the first cell that adds the root to `sys.path`.

## 3. Dataset and exploratory analysis

**Dataset:** LABR, the Large-scale Arabic Book Reviews dataset (Aly and Atiya, 2013).
**Source:** https://github.com/mohamedadaly/LABR, file `data/reviews.tsv` (63,257 reviews), downloaded in December 2026 with `python -m src.download_labr`.
**Version:** the repository has no release tags, so the version is identified by the file checksum: SHA-256 `A72F1B8ECE766C918DFDB3C31C2A2DA4F408DD2F69A24AEF5187C85F313EDB04`.
**Labels:** star ratings mapped to three classes: 1-2 stars negative, 3 stars neutral, 4-5 stars positive.

**Selecting the dataset.** Three candidates were piloted with the same TF-IDF + Logistic Regression pipeline (20k stratified sample, validation macro-F1), see `results/metrics/dataset_pilot.json`:

| Dataset | Classes | Samples after dedupe | Imbalance | Baseline macro-F1 | Verdict |
|---|---|---|---|---|---|
| SANAD | 7 | 63,985 | 1.57 | 0.974 | rejected: no headroom for fine-tuning to show a gain |
| HARD | 3 | 399,179 | 5.14 | 0.785 | eligible, but would need subsampling to about 60k anyway |
| LABR | 3 | 59,900 | 5.14 | 0.578 | chosen: most headroom, no subsampling needed |

**EDA findings (59,900 reviews after deduplication)** (`results/metrics/labr_eda.json`):

- **Class imbalance:** positive 40,401 (67.4%), neutral 11,635 (19.4%), negative 7,864 (13.1%), a 5.14:1 ratio. Accuracy alone would reward predicting "positive" for everything (67% accuracy), so macro-F1 is the primary metric and class weighting was tested.
- **Text length:** mean 346 characters (std 598) and 64 words (std 110). The distribution is heavy-tailed: the median is about 45 tokens, but the 99th percentile exceeds 640 tokens and the longest review has about 6,500.
- **Duplicates and conflicts:** 2,903 exact duplicates and 69 distinct texts that appear under conflicting labels (454 rows) were removed.
- **MSA vs dialect:** reviews are mostly Modern Standard Arabic with a substantial dialectal minority, mainly Egyptian. A marker-word heuristic flags about 16% of a 20k sample (about 58% of flagged reviews Egyptian, 35% Gulf, 7% Levantine). The heuristic is crude, so treat these shares as rough.
- **Label quality:** neutral (3-star) reviews are often clearly positive or negative in text, and some are quotations, which limits the achievable score (section 8).

Sample reviews: negative `لم تكتمل ومؤجلة`; neutral `أكتر جزء عجبنى فى الكتاب دة هو جزء ما وراء العقل` (positive wording, 3-star label); positive `وجدت انها روايه جدا جميله لها معاني عميقه جدا وبها رسائل مختبئه وواضحه اسلوبها مشوق بشكل كبير استمتعت بقراءتها جدا`.

![Class distribution](results/figures/labr_class_distribution.png)
![Text length distribution](results/figures/labr_length_distribution.png)

## 4. Preprocessing and splitting

| Step | Applied to | Reason |
|---|---|---|
| Remove URLs and @mentions | all models | carry no sentiment, add noise |
| Remove diacritics and tatweel | all models | rare and inconsistent in reviews, create spurious token variants |
| Collapse whitespace | all models | tokenization hygiene |
| Normalize alef (أإآ to ا), ya (ى to ي), ta marbuta (ة to ه) | TF-IDF baseline and duplicate detection only | merges spelling variants for sparse n-grams (full cleaning was nominally best for the baseline). For transformers it was worst on AraBERT, since pretrained vocabularies distinguish these letters |

Cleaning level is therefore *full* for the baseline and *light* (without letter normalization) for all three transformers (evidence in section 5, decisions D2 and D5).

**Splitting:** duplicates (after full normalization) and conflicting-label texts are removed *before* splitting, so no text appears in two splits (checked by code). Stratified 80/10/10 split with seed 42: train 47,920, validation 5,990, test 5,990, with matching class proportions in each. Split files and `split_summary.json` are in `data/splits/labr/`.

## 5. Models and hyperparameters

### Baseline
TF-IDF word 1-2-grams + character (`char_wb`) 2-5-grams (sublinear TF, min_df 2), Linear SVM (C = 0.1, balanced class weights). Chosen by a two-stage grid search on the validation set (24 trials, `results/metrics/labr_baseline_trials.csv`). Every top-10 trial used balanced class weights; n-gram settings changed macro-F1 by at most 0.002.

### Transformers
| Model | Hugging Face id | Max length used |
|---|---|---|
| AraBERT v02 | `aubmindlab/bert-base-arabertv02` | 256 |
| CAMeLBERT-mix | `CAMeL-Lab/bert-base-arabic-camelbert-mix` | 256 |
| MARBERT v2 | `UBC-NLP/MARBERTv2` | 256 |

**Maximum length.** A token-length analysis (95th percentile of train, `results/metrics/labr_token_length_report.json`) suggested 320 / 320 / 272, but all training and evaluation used 256 because the report file was missing in the training environment. At 256, about 7.0% (AraBERT), 6.9% (CAMeLBERT) and 5.5% (MARBERT) of training reviews are truncated, against about 5% at the p95 values.

![Token lengths](results/figures/labr_token_lengths.png)

**Final hyperparameters** (all three models):

| Setting | Value | How chosen |
|---|---|---|
| Cleaning | light | preprocessing ablation per model (D5) |
| Class weights | w_c = (n_max / n_c)^0.5, giving positive 1.00, neutral 1.86, negative 2.27, in a weighted cross-entropy loss | alpha grid per model (D6) |
| Learning rate / batch size | 2e-5 / 16 | successive halving on AraBERT, reused for the others (D7) |
| Epochs | up to 6, early stopping on validation macro-F1, patience 2, best epoch restored | |
| Other | linear decay, 10% warmup, weight decay 0.01, fp16, length-grouped batches, seed 42 | fixed |

**Search evidence** (validation macro-F1, 25% of train, 2 epochs, 2 seeds, mean):

| | AraBERT | CAMeLBERT | MARBERT |
|---|---|---|---|
| Cleaning: light / raw / full | **0.6277** / 0.6235 / 0.6188 | 0.6003 / 0.6032 / **0.6040** | **0.6305** / 0.6260 / 0.6272 |
| Alpha 0 / 0.25 / **0.5** / 0.75 / 1 | 0.598 / 0.618 / **0.626** / 0.623 / 0.615 | 0.588 / 0.597 / 0.601 / **0.604** / 0.596 | 0.609 / 0.621 / **0.631** / 0.626 / 0.621 |

Light was best for AraBERT and MARBERT and a tie for CAMeLBERT (spread 0.004). Alpha 0.5 won for AraBERT and MARBERT; for CAMeLBERT 0.75 led by 0.0036, below its seed noise, so the smaller alpha was kept. No weighting (alpha 0) was clearly worst. Learning rate and batch size were searched with successive halving on AraBERT only (8 candidates, 3 rounds); 2e-5 with batch 16 won the final round (0.6558 vs 0.6494).

**Validation results.** Three seeds (42, 43, 44) per model, mean ± std:

| Model | Validation macro-F1 | Mean train time (T4) |
|---|---|---|
| Baseline | 0.593 | 5 s (classifier fit only) |
| AraBERT | 0.6491 ± 0.0041 | 1,507 s |
| CAMeLBERT | 0.6239 ± 0.0066 | 1,456 s |
| MARBERT | 0.6490 ± 0.0013 | 1,275 s |

**Note on the saved checkpoints.** The original seed-42 checkpoints were lost when a Kaggle session ended. The models used for the test evaluation are a seed-42 retrain with identical settings. Their validation macro-F1 is AraBERT 0.6388, CAMeLBERT 0.6160 and MARBERT 0.6537 (`results/retrain/`). The saved AraBERT checkpoint sits about 0.010 below its three-seed mean, so its test score is likely understated.

## 6. Results

### Test set (evaluated once)

| Model | Accuracy | Macro-F1 | F1 negative | F1 neutral | F1 positive |
|---|---|---|---|---|---|
| Baseline (TF-IDF + Linear SVM) | 0.7354 | 0.5979 | 0.5711 | 0.3723 | 0.8504 |
| AraBERT | 0.7267 | 0.6411 | 0.6358 | 0.4490 | 0.8385 |
| CAMeLBERT | 0.7371 | 0.6291 | 0.6135 | 0.4224 | 0.8515 |
| **MARBERT** | 0.7541 | **0.6461** | 0.6440 | 0.4306 | 0.8636 |

Per-class precision and recall are in `results/metrics/labr_test_results.json`.

**Accuracy vs macro-F1.** Accuracy gains are small: MARBERT +1.9 points over the baseline, CAMeLBERT +0.2, AraBERT -0.9. The transformers were trained with class weights, which trade some majority-class accuracy for better recall on the neutral and negative classes, so the improvement shows in macro-F1 and not in accuracy. The bootstrap tests below cover macro-F1 only; accuracy differences were not tested.

**Significance** (paired bootstrap on the test set, 1,000 resamples, macro-F1 difference with 95% interval):

| Comparison | Difference | 95% CI |
|---|---|---|
| AraBERT - baseline | +0.043 | 0.028 to 0.059 |
| CAMeLBERT - baseline | +0.031 | 0.015 to 0.047 |
| MARBERT - baseline | +0.048 | 0.032 to 0.065 |
| MARBERT - AraBERT | +0.005 | -0.010 to 0.020 (tie) |
| MARBERT - CAMeLBERT | +0.017 | 0.002 to 0.033 |
| AraBERT - CAMeLBERT | +0.012 | 0.001 to 0.024 |

All transformers beat the baseline. The gains come from the neutral and negative classes; positive F1 is flat (AraBERT is slightly below the baseline there), which is the cost of class weighting. MARBERT and AraBERT cannot be separated. The CAMeLBERT gaps are borderline, and CAMeLBERT had no separate learning rate search.

**Best model: MARBERT**, selected on validation results and cost (highest validation macro-F1 for the saved checkpoint, tied-best three-seed mean, lowest seed variance, fastest training and CPU inference), not on test results.

![Confusion matrix: MARBERT](results/figures/labr_marbert_test_confusion.png)
![Confusion matrix: AraBERT](results/figures/labr_arabert_test_confusion.png)
![Confusion matrix: CAMeLBERT](results/figures/labr_camelbert_test_confusion.png)
![Confusion matrix: baseline](results/figures/labr_baseline_test_confusion.png)

### Cost of the gain

CPU measurements on an AMD Ryzen 7 5800H (PyTorch 2.15, 8 threads, Windows): latency is the median of 100 single-review calls after 10 warm-ups; throughput uses 128 reviews in batches of 32.

| Model | Test macro-F1 | Parameters | Size on disk | CPU latency | Throughput | Train time (GPU) |
|---|---|---|---|---|---|---|
| Baseline | 0.598 | - | 27.8 MB | 2.3 ms | 1,275 reviews/s | 5 s (fit only) |
| AraBERT | 0.641 | 135.2 M | 518 MB | 69.0 ms | 12.0 reviews/s | 1,507 s |
| CAMeLBERT | 0.629 | 109.1 M | 417 MB | 64.0 ms | 11.8 reviews/s | 1,456 s |
| MARBERT | 0.646 | 162.8 M | 625 MB | 60.9 ms | 12.5 reviews/s | 1,275 s |

Finetuning buys +0.03 to +0.05 macro-F1 (and between -0.9 and +1.9 points of accuracy) for about 26-30x the latency, about 100x lower throughput and 15-22x the size. The baseline's training time is the classifier fit only; it excludes TF-IDF vectorization and the grid search. MARBERT has the most parameters but is the fastest transformer, because most of its extra parameters are embeddings and its tokenizer produces shorter sequences.

**Trained models:** [Hugging Face Hub repository](https://huggingface.co/Yazan-Ashour/arabic-book-review-sentiment) with the folders `marbert/`, `arabert/` and `camelbert/`. Download each folder into `models/<name>/`; the demo downloads MARBERT automatically. The baseline is `models/baseline/labr_baseline.joblib`.

## 7. Overfitting and calibration

![AraBERT loss](results/figures/labr_arabert_loss_curves_seed42.png)
![CAMeLBERT loss](results/figures/labr_camelbert_loss_curves_seed42.png)
![MARBERT loss](results/figures/labr_marbert_loss_curves_seed42.png)

Curves for the other seeds are in `results/figures/`. In all nine runs, training loss falls from about 0.8 to 0.14-0.29 while validation loss reaches its minimum at epoch 1-2 and then rises, up to 1.2-2.0 (CAMeLBERT is the worst). The training loss also drops in steps at each epoch boundary, a sign of memorization. Validation macro-F1 and accuracy plateau instead of falling, because they depend only on the predicted class, while cross entropy punishes confident mistakes. We therefore stopped on validation macro-F1 (patience 2) and restored the best epoch. Stopping at the loss minimum would have lost roughly 0.01-0.02 macro-F1 in most runs.

**The model is overconfident** (expected calibration error 0.180 on the test set, mean confidence 0.934 against accuracy 0.754). A single temperature (T = 2.40) fitted on the validation set reduces test ECE to 0.037 without changing any prediction, and `predict.py` applies it:

| | ECE | Negative log-likelihood | Mean confidence |
|---|---|---|---|
| Test, before | 0.180 | 0.945 | 0.934 |
| Test, after (T = 2.40) | 0.037 | 0.639 | 0.770 |

Calibration fixes average reliability. An individual wrong answer can still carry a confidence around 0.9.

## 8. Error analysis

MARBERT misclassifies 1,473 of 5,990 test reviews (24.6%). Error types: neutral to positive 537, positive to neutral 423, negative to neutral 218, neutral to negative 131, negative to positive 105, positive to negative 59. So 89% of errors involve the neutral class, and only 11% flip polarity directly. 64% of errors have a confidence of at least 0.9. Short texts are not harder (accuracy 0.779 for 5 words or fewer, against 0.752 for longer reviews), and errors are not over represented in dialect text (15.7% of errors against 16.2% of the dataset).

A sample of 34 errors (the 10 most confident plus 24 stratified by error type) was tagged manually by one annotator (`results/error_analysis/labr_marbert_error_sample.csv`):

| Tag | Stratified (24) | Top-confidence (10) | Total |
|---|---|---|---|
| label noise (label contradicts the text) | 15 | 9 | 24 |
| ambiguous (mixed or borderline) | 4 | 1 | 5 |
| model error (label looks right, model wrong) | 4 | 0 | 4 |
| other (no sentiment content) | 1 | 0 | 1 |
| dialect, very short, sarcasm/negation | 0 | 0 | 0 |

Typical label problems: a review praised as "مبهرة ومذهلة" labelled negative, a review saying "ندمت على شرائها" (regretted buying it) labelled neutral, and enthusiastic reviews labelled neutral. The model's most confident errors are almost all of this kind. Six borderline rows could be read as ambiguous instead, which would lower label noise to about half of the sample (46% of the stratified rows). The top-confidence rows are enriched for label noise by design, so the sample cannot be extrapolated to a share of all errors. Official labels were not changed, so reported scores understate agreement with the review text.

## 9. Inference

```python
from src.predict import SentimentPredictor

predictor = SentimentPredictor("labr")
predictor.predict("رواية رائعة بأسلوب سلس وشخصيات عميقة")
```

Command line (one review per line in a UTF-8 file):

```bash
python -m src.predict --file texts.txt
```

`predict` returns the label, the calibrated confidence and all class probabilities, using the same cleaning as training. Results on 15 reviews written for this project (full set of 16 in `results/metrics/labr_inference_tests.csv`; 13 of 16 correct):

| Category | Text | Expected | Predicted | Confidence |
|---|---|---|---|---|
| MSA | رواية رائعة بأسلوب سلس وشخصيات عميقة، أنصح بقراءتها بشدة. | positive | positive | 0.690 |
| MSA | كتاب ممل ومكرر، ولم أستفد منه شيئا وندمت على شرائه. | negative | negative | 0.899 |
| MSA | الكتاب متوسط المستوى، فيه فصول جيدة وأخرى ضعيفة. | neutral | **negative** | 0.874 |
| Egyptian | الكتاب ده تحفة بجد، قريته في يومين ومقدرتش أسيبه. | positive | positive | 0.842 |
| Egyptian | مش عاجبني خالص، الحوار تقيل والأحداث بطيئة جدا. | negative | negative | 0.901 |
| Levantine | كتير حلوة هالرواية، الأسلوب مشوق وخلصتها بنفس واحد. | positive | positive | 0.849 |
| Levantine | ما عجبتني أبدا، كتير مملة وما في فيها شي جديد. | negative | negative | 0.900 |
| Gulf | وايد حلوة القصة، مره استمتعت فيها وأنصح كل واحد يقراها. | positive | positive | 0.792 |
| Gulf | ما عجبني الكتاب، ممل وايد وما قدرت أخلصه. | negative | negative | 0.898 |
| Negation | ليست رواية سيئة على الإطلاق، بل أعجبتني كثيرا. | positive | positive | 0.517 |
| Sarcasm | يا سلام، كتاب رائع فعلا، نمت بعد عشر دقائق من بدايته! | negative | **positive** | 0.867 |
| Very short | ممتاز | positive | positive | 0.819 |
| Very short | سيء جدا | negative | negative | 0.886 |
| Mixed | الفكرة ممتازة لكن التنفيذ مخيب للآمال والنهاية ضعيفة. | neutral | **negative** | 0.548 |
| Levantine (Palestinian) | حلو بس مش احسن اشي | neutral | neutral | 0.697 |

This is a qualitative check, not a benchmark: the sentences are short and mostly unambiguous, and the real test error rate is 24.6%. Dialect sentences (Egyptian, Levantine, Gulf) were all handled correctly. Failures: an explicit "average" review, sarcasm, and a mixed review that is arguable.

## 10. Demo

A Streamlit app (`app.py`) serves the best model (MARBERT) with the same cleaning and calibrated confidence as `predict.py`.

- **Analyze:** class probabilities, a switch between raw and calibrated confidence, and word-level highlighting. Each word is removed in turn and the change in the predicted class probability is shown. This is a rough guide, not SHAP or LIME. A gallery of hard cases (sarcasm, mixed reviews, label problems) shows the model's limits.
- **Error explorer:** browse the 1,473 misclassified test reviews, filter by error type and confidence, and see the manual tags from the error analysis.

```bash
streamlit run app.py
```

![Analyze tab](results/figures/demo_analyze.png)
![Error explorer tab](results/figures/demo_explorer.png)

## 11. Limitations

- **Label quality.** Labels come from star ratings, and 3 star reviews are often clearly positive or negative in text. This caps achievable scores (neutral F1 stays near 0.43-0.45) and makes the test labels noisy. Error analysis findings come from a 34-row sample tagged by one annotator.
- **One saved seed per model.** Test results use a single seed 42 checkpoint per model, so small gaps between models (MARBERT vs AraBERT) are not established. The saved AraBERT checkpoint is about 0.010 below its own three seed validation mean.
- **Unequal tuning.** Learning rate and batch size were searched on AraBERT only and reused. CAMeLBERT (lowest score) may be under-tuned. Cleaning level and alpha were searched per model, but with short runs on 25% of the data and two seeds, so small differences are within noise.
- **Max length 256** was used instead of the analysed 320/320/272, truncating about 5 7% of reviews.
- **Overconfidence.** Fine-tuning overfits in loss after epoch 1 2. Temperature scaling fixes average calibration only.
- **Sarcasm and neutral class.** Sarcasm is rare in star rated book reviews and is misread; the neutral class has the lowest F1 for all models.
- **Domain and dialect.** The data are book reviews, mostly MSA with Egyptian dialect, so results may not transfer to other domains or dialects. The dialect shares come from a crude marker word heuristic.
- **Cost measurements** come from one CPU (Ryzen 7 5800H); the baseline's training time excludes vectorization and the search. Training times are means of the three original runs on a Kaggle T4.
- **Retrained checkpoints.** The saved checkpoints are a retrain of the original seed 42 models, whose files were lost.

## 12. Reproducing the experiments

| Step | Command or notebook |
|---|---|
| Download data and build splits | `python -m src.download_labr`, `python -m src.make_splits --dataset labr` |
| Dataset pilot and EDA | `notebooks/01_pilot_and_eda.ipynb` |
| Baseline ablation and grid search | `notebooks/02_baseline.ipynb` |
| Token lengths, searches, final training (GPU) | `notebooks/03_finetune.ipynb` |
| Test evaluation, significance, cost table, error sample, calibration | `notebooks/04_evaluation.ipynb` |
| Inference tests | `notebooks/05_inference_tests.ipynb` |

Seed 42 is used throughout (`src/config.py`).