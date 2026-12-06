# MarketPulse: Next-Day Stock Trend Prediction

Predict whether an individual stock's **next trading-day adjusted-close return** will be **Down**, **Stable**, or **Up** using historical stock prices, trading volume, and market/macro indicators. The repository contains the supplied XGBoost and CatBoost experiments, adapted from Colab for local use, plus the project slides.

## Task

For ticker $i$ on trading date $t$:

$$r_{i,t+1}=\frac{P^{adj}_{i,t+1}}{P^{adj}_{i,t}}-1$$

| Class | Next-trading-day return |
| --- | --- |
| Down | $r < -2\%$ |
| Stable | $-2\% \le r \le 2\%$ |
| Up | $r > 2\%$ |

One observation is one ticker on one date. The outcome is calculated only for training and evaluation; it is **never a model input**. Features use information on or before date $t$, and splits follow calendar time.

## Repository layout

```text
data/raw/                      Place the two source CSVs here (not tracked)
docs/presentation.pdf          Original project presentation
notebooks/xgboost.ipynb        Local, output-free XGBoost notebook
notebooks/catboost.ipynb       Local, output-free CatBoost notebook
src/marketpulse/
  xgboost_experiment.py        XGBoost experiment and evaluation
  catboost_experiment.py       CatBoost experiment and evaluation
tests/                         Small data-pipeline checks
results/                       Generated metrics/models (not tracked)
```

The presentation also discusses SARIMAX, LSTM, and Extra Trees. Their training notebooks were **not among the supplied files**, so this repository does not claim to reproduce those experiments.

## Data

Copy the original files to `data/raw/` with these exact names:

```text
data/raw/master_stock_data.csv
data/raw/stock_data.csv
```

The supplied stock file has 2,219,678 data rows and is about 243 MB. It is ignored by Git, along with the macro CSV, because the dataset's redistribution terms were not supplied and the large file exceeds normal GitHub file limits. See [data/README.md](data/README.md) for columns and availability notes.

## Run locally

Use Python 3.10–3.12 and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run either model from the repository root:

```bash
python src/marketpulse/xgboost_experiment.py --save-model
python src/marketpulse/catboost_experiment.py
```

XGBoost defaults to the optimized feature set, one-day horizon, ±2% labels, class-balanced sample weights, and 800 trees with early stopping. CatBoost defaults to the simpler feature set in its supplied notebook, balanced class weights, 200 iterations, and **CPU**; add `--task-type GPU` if your environment supports it. Both use data through 2019 for training, 2020–2021 for validation, and 2022–February 2024 for testing. The supplied CSV extends beyond the slide deck's test period, so the XGBoost command caps its test by default; override with `--test-end YYYY-MM-DD` to study later dates.

XGBoost also supports `--variant baseline`, `--class-weight none`, `--horizon`, `--threshold`, and custom CSV paths. For a short smoke run, use `--n-estimators 20`. Metrics and saved models appear in `results/`. Notebook users can open the files in `notebooks/` and run cells in order after placing the CSVs in `data/raw/`.

## Evaluation

The slides report one-vs-rest ROC-AUC values of **0.672 Down**, **0.713 Stable**, and **0.690 Up** for XGBoost. The CatBoost slides report **0.630 Down**, **0.705 Stable**, and **0.682 Up**, with 0.673 macro ROC-AUC. These are results shown in the supplied presentation, **not new runs of this repository**. The two notebooks use different features and split details, so treat the comparison as descriptive rather than a controlled model benchmark.

The classes are imbalanced: Stable is about 77% of the held-out observations. Review **macro F1**, **balanced accuracy**, per-class ROC-AUC, and confusion matrices alongside accuracy. Class weighting improves attention to the minority classes but may increase false Up/Down alerts.

## Important modeling limits

- Predict after the market close on date $t$; same-day OHLC, volume, and market values are not available before then.
- Some macro variables, such as joblessness, may be published later or revised. A production forecast must join each value by its **actual release time**, rather than its observation date.
- The historical ticker universe can have survivorship or selection bias. Results may not generalize to newly listed or delisted stocks.
- AUC measures ranking, not trading profit or calibrated probabilities. This project does not evaluate transaction costs or a trading strategy.

## Source files

This repository was assembled from the two CSVs, the XGBoost/other-model notebook, the CatBoost notebook, and the 32-page project presentation supplied by Philips Dang, Edward Zhou, Johnathon Chen, Jack Yao, and Lauren Sun.
