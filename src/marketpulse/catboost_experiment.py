"""Reproducible local version of the supplied CatBoost notebook."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LABELS = ["Down", "Stable", "Up"]
FEATURES = [
    "Ticker", "return_1d", "return_5d", "return_20d",
    "volatility_5d", "volatility_20d", "ma_ratio_5", "ma_ratio_20",
    "volume_change", "daily_range", "vix", "sp500", "djia",
    "hsi", "us3m", "joblessness",
]


def prepare_data(stock_path: Path, macro_path: Path) -> pd.DataFrame:
    stock = pd.read_csv(stock_path, low_memory=False)
    macro = pd.read_csv(macro_path, low_memory=False).rename(columns={"dt": "Date"})
    stock["Date"] = pd.to_datetime(stock["Date"], errors="coerce")
    macro["Date"] = pd.to_datetime(macro["Date"], errors="coerce")
    stock = stock.dropna(subset=["Date", "Ticker", "Adj Close"])
    stock = stock.drop_duplicates(["Ticker", "Date"], keep="last")
    stock = stock.sort_values(["Ticker", "Date"]).reset_index(drop=True)
    macro = macro.dropna(subset=["Date"]).drop_duplicates(["Date"], keep="last")
    macro = macro.sort_values("Date")
    for column in ["Adj Close", "Close", "High", "Low", "Volume"]:
        stock[column] = pd.to_numeric(stock[column], errors="coerce")
    stock = stock.loc[(stock["Adj Close"] > 0) & (stock["Close"] > 0)].copy()
    for column in macro.columns.drop("Date"):
        macro[column] = pd.to_numeric(macro[column], errors="coerce")

    grouped = stock.groupby("Ticker", sort=False)
    for period in [1, 5, 20]:
        stock[f"return_{period}d"] = grouped["Adj Close"].pct_change(
            period, fill_method=None
        )
    for period in [5, 20]:
        stock[f"volatility_{period}d"] = stock.groupby("Ticker")["return_1d"].transform(
            lambda series, n=period: series.rolling(n, min_periods=n).std()
        )
        moving_average = grouped["Adj Close"].transform(
            lambda series, n=period: series.rolling(n, min_periods=n).mean()
        )
        stock[f"ma_ratio_{period}"] = stock["Adj Close"] / moving_average
    stock["volume_change"] = grouped["Volume"].pct_change(fill_method=None)
    stock["daily_range"] = (stock["High"] - stock["Low"]) / stock["Close"]
    stock["next_return"] = grouped["Adj Close"].shift(-1) / stock["Adj Close"] - 1
    stock["target_date"] = grouped["Date"].shift(-1)
    stock = stock.replace([np.inf, -np.inf], np.nan)
    stock = stock.dropna(subset=["next_return", "target_date"])
    stock["target"] = np.select(
        [stock["next_return"] < -0.02, stock["next_return"] > 0.02],
        ["Down", "Up"], default="Stable",
    )

    data = stock.merge(macro, on="Date", how="left", validate="many_to_one")
    data[FEATURES[1:]] = data[FEATURES[1:]].replace([np.inf, -np.inf], np.nan)
    data["Ticker"] = data["Ticker"].astype(str)
    data[FEATURES[1:]] = data[FEATURES[1:]].astype("float32")
    return data


def split_data(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = data.loc[data["target_date"] < "2020-01-01"].copy()
    validation = data.loc[
        (data["Date"] >= "2020-01-01") & (data["target_date"] < "2022-01-01")
    ].copy()
    test = data.loc[
        (data["Date"] >= "2022-01-01") & (data["target_date"] < "2024-03-01")
    ].copy()
    return train, validation, test


def evaluate(model: CatBoostClassifier, frame: pd.DataFrame) -> dict:
    true = frame["target"]
    predicted = model.predict(frame[FEATURES]).ravel()
    probabilities = model.predict_proba(frame[FEATURES])
    result = {
        "rows": int(len(frame)),
        "accuracy": float(accuracy_score(true, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(true, predicted)),
        "macro_f1": float(f1_score(true, predicted, average="macro")),
        "confusion_matrix": confusion_matrix(true, predicted, labels=LABELS).tolist(),
        "actual_share": true.value_counts(normalize=True).reindex(LABELS, fill_value=0).to_dict(),
        "predicted_share": pd.Series(predicted).value_counts(normalize=True).reindex(LABELS, fill_value=0).to_dict(),
    }
    if true.nunique() == len(LABELS):
        result["macro_auc_ovr"] = float(
            roc_auc_score(true, probabilities, multi_class="ovr", average="macro", labels=model.classes_)
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stock-path", type=Path, default=PROJECT_ROOT / "data/raw/master_stock_data.csv")
    parser.add_argument("--macro-path", type=Path, default=PROJECT_ROOT / "data/raw/stock_data.csv")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--task-type", choices=["CPU", "GPU"], default="CPU")
    args = parser.parse_args()
    data = prepare_data(args.stock_path, args.macro_path)
    train, validation, test = split_data(data)
    if min(len(train), len(validation), len(test)) == 0:
        raise ValueError("All chronological splits must contain observations.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model = CatBoostClassifier(
        iterations=args.iterations,
        learning_rate=0.05,
        depth=6,
        loss_function="MultiClass",
        auto_class_weights="Balanced",
        random_seed=42,
        task_type=args.task_type,
        train_dir=str(args.output_dir / "catboost_info"),
        verbose=10,
    )
    model.fit(
        train[FEATURES], train["target"],
        cat_features=["Ticker"],
        eval_set=(validation[FEATURES], validation["target"]),
        early_stopping_rounds=30,
        use_best_model=True,
    )
    results = {
        "model": "CatBoost",
        "threshold": 0.02,
        "horizon_trading_days": 1,
        "features": FEATURES,
        "splits": {"train": len(train), "validation": len(validation), "test": len(test)},
        "validation": evaluate(model, validation),
        "test": evaluate(model, test),
    }
    (args.output_dir / "catboost_metrics.json").write_text(json.dumps(results, indent=2))
    model.save_model(str(args.output_dir / "catboost_model.cbm"))
    print(json.dumps(results["test"], indent=2))


if __name__ == "__main__":
    main()
