# csci3052u-project-group30

## Project summary

Three-class sentiment classification (smile / ok / cry) of Cantonese restaurant reviews from OpenRice. We compare a constant-label baseline, a character-bigram TF-IDF logistic regression, and three fine-tuned BERT models (Cantonese, Chinese, multilingual). Headline result, test macro F1: Cantonese BERT 0.7994 ± 0.0008 over five seeds, logistic regression 0.7556, constant label 0.1667.

## Environment setup

Tested with Python 3.14 on Linux. The baselines and analysis scripts run on CPU. BERT fine-tuning was run on one NVIDIA RTX 5060 Ti (16 GB) and needs a CUDA GPU.

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data setup

Nothing to download. The three splits are already in the repo as `data/sentiment/train.jsonl`, `valid.jsonl` and `test.jsonl` (9,999 / 999 / 999 reviews).

Source: [toastynews/openrice-senti](https://github.com/toastynews/openrice-senti), CC-BY-4.0, in the JSONL form used by the CantoNLU benchmark. The reviews belong to their authors, so the data is for coursework only. See `data/sentiment/readme.md` for the full note.

## Main result regeneration

Run everything from `data/sentiment`.

```
cd data/sentiment
python naive_baseline.py
python lr_baseline.py
python plot_lr.py
python ../../eda/uncertainty.py
python ../../eda/sensitivity_robustness.py
```

These five need no GPU. The saved BERT predictions are in the repo, so the two `eda` scripts work without retraining. On a laptop CPU: a few seconds for the naive baseline, then about 2 to 3 minutes for each of the others.

To retrain BERT (GPU needed), one run per model and seed:

```
python bert_finetune.py hon9kon9ize/bert-base-cantonese --seed=42 --test
```

- Models: `hon9kon9ize/bert-base-cantonese`, `bert-base-chinese`, `bert-base-multilingual-cased`
- Seeds: 42, 43, 44, 45, 46
- Runtime: about 6.5 to 7 minutes per run on the RTX 5060 Ti, about 1 hour 40 minutes for all 15 runs
- Add `--smoke` for a 15 second check that the script works (200 reviews, 1 epoch)

Output files:

- `data/sentiment/predictions/trainer_batch16/<model>_seed<N>_results.json` (settings and train / validation / test macro F1 for the run)
- `data/sentiment/predictions/trainer_batch16/<model>_seed<N>_valid_preds.jsonl` and `_test_preds.jsonl`
- `docs/c_sweep.png` and `docs/confusion_matrix.png` from `plot_lr.py`
- `docs/experiment_log.csv` has one row per run

The BERT rows of the main table are the mean and standard deviation of `test_macro_f1` across the five `_results.json` files of each model.

## Expected output

`naive_baseline.py`:

```
Naive baseline prediction: smile
Validation macro F1: 0.1667
```

`lr_baseline.py`:

```
best valid score: 0.7705
best C: 3.0
```

`eda/uncertainty.py` (seed 42 runs):

```
BOOTSTRAP 95% CI (1000 resamples, test macro F1)
Model                   Observed    Lower    Upper
Logistic regression       0.7556   0.7284   0.7813
Multilingual BERT         0.7797   0.7535   0.8068
Chinese BERT              0.7961   0.7699   0.8206
Cantonese BERT            0.8001   0.7768   0.8238
```

Five-seed test macro F1 (mean ± SD): Cantonese BERT 0.7994 ± 0.0008, Chinese BERT 0.7954 ± 0.0024, multilingual BERT 0.7819 ± 0.0048.

Scores can move in the fourth decimal across library versions and hardware.
