# csci3052u-project-group30
Cantonese sentiment analysis on OpenRice reviews (smile / ok / cry): a constant-label baseline, character-bigram logistic regression, and three fine-tuned BERT models.

## How to run

Tested with Python 3.14 on Linux. The BERT step needs a CUDA GPU (about 7 minutes per model per seed on an RTX 5060 Ti); everything else runs on CPU.

```
pip install -r requirements.txt
cd data/sentiment
python naive_baseline.py
python lr_baseline.py
python bert_finetune.py hon9kon9ize/bert-base-cantonese --seed=42 --test
python ../../eda/uncertainty.py
python ../../eda/sensitivity_robustness.py
```

For the other two models, swap the model name for `bert-base-chinese` or `bert-base-multilingual-cased`. Seeds used: 42 to 46.

Saved predictions and scores for every run are in `data/sentiment/predictions/`, so the two `eda` scripts work without retraining. One row per run is in `docs/experiment_log.csv`.
