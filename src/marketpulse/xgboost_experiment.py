from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STOCK_PATH = PROJECT_ROOT / "data/raw/master_stock_data.csv"
DEFAULT_MACRO_PATH = PROJECT_ROOT / "data/raw/stock_data.csv"

LABEL_NAMES = ["down", "stable", "up"]
LABEL_TO_ID = {label: index for index, label in enumerate(LABEL_NAMES)}


BASELINE_STOCK_FEATURES = [
    "return_1d",
    "return_5d",
    "return_10d",
    "return_20d",
    "close_to_ma5",
    "close_to_ma20",
    "volatility_5d",
    "volatility_20d",
    "high_low_range",
    "open_close_return",
    "volume_change_1d",
    "volume_ratio_20d",
    "Dividends",
    "Stock Splits",
]

BASELINE_MACRO_FEATURES = [
    "vix",
    "ads",
    "us3m",
    "joblessness",
    "epu",
    "GPRD",
    "sp500_return_1d",
    "djia_return_1d",
    "hsi_return_1d",
    "vix_change_1d",
    "sp500_volume_change",
    "djia_volume_change",
    "us3m_change_5d",
    "ads_change_5d",
    "epu_change_5d",
    "gprd_change_5d",
]

ENHANCED_FEATURES = [
    "return_2d",
    "return_3d",
    "return_60d",
    "close_to_ma10",
    "close_to_ma50",
    "close_to_ma200",
    "volatility_10d",
    "volatility_60d",
    "overnight_gap",
    "volume_change_5d",
    "volume_ratio_5d",
    "rsi_14",
    "atr_ratio_14",
    "bollinger_z_20",
    "sp500_return_5d",
    "sp500_return_20d",
    "djia_return_5d",
    "hsi_return_5d",
    "vix_change_5d",
    "vix_z_20",
    "us3m_change_20d",
    "ads_change_20d",
    "relative_return_1d",
    "relative_return_5d",
    "relative_return_20d",
    "return_5d_rank",
    "return_20d_rank",
    "volatility_20d_rank",
    "volume_ratio_20d_rank",
    "day_of_week",
    "month",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stock-path", type=Path, default=DEFAULT_STOCK_PATH)
    parser.add_argument("--macro-path", type=Path, default=DEFAULT_MACRO_PATH)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument(
        "--variant",
        choices=["baseline", "optimized"],
        default="optimized",
    )
    parser.add_argument(
        "--class-weight",
        choices=["balanced", "sqrt_balanced", "none"],
        default="balanced",
    )
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--threshold", type=float, default=0.02)
    parser.add_argument(
        "--label-mode",
        choices=["fixed", "volatility"],
        default="fixed",
    )
    parser.add_argument("--volatility-multiplier", type=float, default=0.5)
    parser.add_argument("--train-start", default=None)
    parser.add_argument("--train-end", default="2019-12-31")
    parser.add_argument("--validation-end", default="2021-12-31")
    parser.add_argument("--test-end", default="2024-02-16")
    parser.add_argument("--save-model", action="store_true")
    parser.add_argument("--n-estimators", type=int, default=None)
    return parser.parse_args()


def add_stock_features(
    stock: pd.DataFrame,
    horizon: int,
    threshold: float,
    label_mode: str,
    volatility_multiplier: float,
) -> pd.DataFrame:
    stock = stock.copy()
    stock["Date"] = pd.to_datetime(stock["Date"], errors="coerce")

    numeric_columns = [
        "Adj Close",
        "Close",
        "Dividends",
        "High",
        "Low",
        "Open",
        "Stock Splits",
        "Volume",
    ]
    for column in numeric_columns:
        stock[column] = pd.to_numeric(stock[column], errors="coerce")

    stock = (
        stock.dropna(subset=["Date", "Ticker", "Adj Close"])
        .drop_duplicates(subset=["Date", "Ticker"])
        .sort_values(["Ticker", "Date"])
        .reset_index(drop=True)
    )
    valid_prices = (
        (stock["Adj Close"] > 0)
        & (stock["Close"] > 0)
        & (stock["Open"] > 0)
        & (stock["High"] > 0)
        & (stock["Low"] > 0)
    )
    stock = stock.loc[valid_prices].copy()
    grouped = stock.groupby("Ticker", sort=False)

    for period in [1, 2, 3, 5, 10, 20, 60]:
        stock[f"return_{period}d"] = grouped["Adj Close"].pct_change(
            period,
            fill_method=None,
        )

    for window in [5, 10, 20, 50, 200]:
        moving_average = grouped["Adj Close"].transform(
            lambda values, size=window: values.rolling(size, min_periods=size).mean()
        )
        stock[f"close_to_ma{window}"] = stock["Adj Close"] / moving_average - 1

    for window in [5, 10, 20, 60]:
        stock[f"volatility_{window}d"] = stock.groupby(
            "Ticker", sort=False
        )["return_1d"].transform(
            lambda values, size=window: values.rolling(size, min_periods=size).std()
        )

    stock["high_low_range"] = (stock["High"] - stock["Low"]) / stock["Close"]
    stock["open_close_return"] = (stock["Close"] - stock["Open"]) / stock["Open"]
    prior_close = grouped["Close"].shift(1)
    stock["overnight_gap"] = stock["Open"] / prior_close - 1
    stock["volume_change_1d"] = grouped["Volume"].pct_change(1, fill_method=None)
    stock["volume_change_5d"] = grouped["Volume"].pct_change(5, fill_method=None)

    for window in [5, 20]:
        volume_average = grouped["Volume"].transform(
            lambda values, size=window: values.rolling(size, min_periods=size).mean()
        )
        stock[f"volume_ratio_{window}d"] = stock["Volume"] / volume_average

    price_delta = grouped["Adj Close"].diff()
    gains = price_delta.clip(lower=0)
    losses = -price_delta.clip(upper=0)
    average_gain = gains.groupby(stock["Ticker"]).transform(
        lambda values: values.rolling(14, min_periods=14).mean()
    )
    average_loss = losses.groupby(stock["Ticker"]).transform(
        lambda values: values.rolling(14, min_periods=14).mean()
    )
    relative_strength = average_gain / average_loss.replace(0, np.nan)
    stock["rsi_14"] = 100 - 100 / (1 + relative_strength)
    stock.loc[(average_loss == 0) & (average_gain > 0), "rsi_14"] = 100

    true_range = pd.concat(
        [
            stock["High"] - stock["Low"],
            (stock["High"] - prior_close).abs(),
            (stock["Low"] - prior_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    average_true_range = true_range.groupby(stock["Ticker"]).transform(
        lambda values: values.rolling(14, min_periods=14).mean()
    )
    stock["atr_ratio_14"] = average_true_range / stock["Close"]

    rolling_mean_20 = grouped["Adj Close"].transform(
        lambda values: values.rolling(20, min_periods=20).mean()
    )
    rolling_std_20 = grouped["Adj Close"].transform(
        lambda values: values.rolling(20, min_periods=20).std()
    )
    stock["bollinger_z_20"] = (stock["Adj Close"] - rolling_mean_20) / rolling_std_20

    stock["future_adj_close"] = grouped["Adj Close"].shift(-horizon)
    stock["target_date"] = grouped["Date"].shift(-horizon)
    stock["future_return"] = stock["future_adj_close"] / stock["Adj Close"] - 1
    if label_mode == "volatility":
        row_threshold = (
            volatility_multiplier
            * stock["volatility_20d"]
            * np.sqrt(horizon)
        )
    else:
        row_threshold = pd.Series(threshold, index=stock.index)
    stock["label_threshold"] = row_threshold
    stock["target"] = pd.Series(pd.NA, index=stock.index, dtype="string")
    valid_target = stock["future_return"].notna() & row_threshold.notna()
    stock.loc[
        valid_target & (stock["future_return"] > row_threshold),
        "target",
    ] = "up"
    stock.loc[
        valid_target & (stock["future_return"] < -row_threshold),
        "target",
    ] = "down"
    stable = valid_target & (stock["future_return"].abs() <= row_threshold)
    stock.loc[stable, "target"] = "stable"
    stock["target_encoded"] = stock["target"].map(LABEL_TO_ID)
    return stock


def add_macro_features(macro: pd.DataFrame) -> pd.DataFrame:
    macro = macro.rename(columns={"dt": "Date"}).copy()
    macro["Date"] = pd.to_datetime(macro["Date"], errors="coerce")
    macro = (
        macro.dropna(subset=["Date"])
        .drop_duplicates(subset=["Date"])
        .sort_values("Date")
        .reset_index(drop=True)
    )
    for column in macro.columns.drop("Date"):
        macro[column] = pd.to_numeric(macro[column], errors="coerce")

    for index_name in ["sp500", "djia", "hsi"]:
        for period in [1, 5, 20]:
            macro[f"{index_name}_return_{period}d"] = macro[index_name].pct_change(
                period,
                fill_method=None,
            )

    macro["vix_change_1d"] = macro["vix"].pct_change(1, fill_method=None)
    macro["vix_change_5d"] = macro["vix"].pct_change(5, fill_method=None)
    vix_mean_20 = macro["vix"].rolling(20, min_periods=20).mean()
    vix_std_20 = macro["vix"].rolling(20, min_periods=20).std()
    macro["vix_z_20"] = (macro["vix"] - vix_mean_20) / vix_std_20
    macro["sp500_volume_change"] = macro["sp500_volume"].pct_change(
        fill_method=None
    )
    macro["djia_volume_change"] = macro["djia_volume"].pct_change(
        fill_method=None
    )
    for period in [5, 20]:
        macro[f"us3m_change_{period}d"] = macro["us3m"].diff(period)
        macro[f"ads_change_{period}d"] = macro["ads"].diff(period)
    macro["epu_change_5d"] = macro["epu"].pct_change(5, fill_method=None)
    macro["gprd_change_5d"] = macro["GPRD"].pct_change(5, fill_method=None)
    return macro.replace([np.inf, -np.inf], np.nan)


def build_model_data(
    stock_path: Path,
    macro_path: Path,
    horizon: int,
    threshold: float,
    label_mode: str,
    volatility_multiplier: float,
) -> pd.DataFrame:
    print("Reading source files...", flush=True)
    stock = pd.read_csv(stock_path, low_memory=False)
    macro = pd.read_csv(macro_path, low_memory=False)
    print("Creating stock features and target...", flush=True)
    stock = add_stock_features(
        stock,
        horizon,
        threshold,
        label_mode,
        volatility_multiplier,
    )
    print("Creating macro features...", flush=True)
    macro = add_macro_features(macro)
    print("Merging sources...", flush=True)
    data = stock.merge(macro, on="Date", how="inner", validate="many_to_one")
    data = data.replace([np.inf, -np.inf], np.nan)
    data = data.dropna(subset=["target", "target_encoded", "target_date"])
    data = data.sort_values(["Ticker", "Date"]).reset_index(drop=True)

    data["relative_return_1d"] = data["return_1d"] - data["sp500_return_1d"]
    data["relative_return_5d"] = data["return_5d"] - data["sp500_return_5d"]
    data["relative_return_20d"] = data["return_20d"] - data["sp500_return_20d"]
    rank_columns = [
        "return_5d",
        "return_20d",
        "volatility_20d",
        "volume_ratio_20d",
    ]
    for column in rank_columns:
        data[f"{column}_rank"] = data.groupby("Date")[column].rank(pct=True)
    data["day_of_week"] = data["Date"].dt.dayofweek
    data["month"] = data["Date"].dt.month
    return data.replace([np.inf, -np.inf], np.nan)


def split_data(
    data: pd.DataFrame,
    train_start: str | None,
    train_end: str,
    validation_end: str,
    test_end: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_end_date = pd.Timestamp(train_end)
    validation_end_date = pd.Timestamp(validation_end)
    train_mask = data["target_date"] <= train_end_date
    if train_start:
        train_mask &= data["Date"] >= pd.Timestamp(train_start)
    validation_mask = (
        (data["Date"] > train_end_date)
        & (data["target_date"] <= validation_end_date)
    )
    test_mask = data["Date"] > validation_end_date
    if test_end:
        test_mask &= data["target_date"] <= pd.Timestamp(test_end)
    return (
        data.loc[train_mask].copy(),
        data.loc[validation_mask].copy(),
        data.loc[test_mask].copy(),
    )


def metric_summary(y_true: pd.Series, predictions: np.ndarray, probabilities: np.ndarray) -> dict:
    report = classification_report(
        y_true,
        predictions,
        labels=[0, 1, 2],
        target_names=LABEL_NAMES,
        zero_division=0,
        output_dict=True,
    )
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predictions)),
        "macro_f1": float(f1_score(y_true, predictions, average="macro")),
        "weighted_f1": float(f1_score(y_true, predictions, average="weighted")),
        "log_loss": float(log_loss(y_true, probabilities, labels=[0, 1, 2])),
        "confusion_matrix": confusion_matrix(
            y_true,
            predictions,
            labels=[0, 1, 2],
        ).tolist(),
        "classification_report": report,
    }


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    data = build_model_data(
        args.stock_path,
        args.macro_path,
        args.horizon,
        args.threshold,
        args.label_mode,
        args.volatility_multiplier,
    )
    train, validation, test = split_data(
        data,
        args.train_start,
        args.train_end,
        args.validation_end,
        args.test_end,
    )
    numeric_features = BASELINE_STOCK_FEATURES + BASELINE_MACRO_FEATURES
    if args.variant == "optimized":
        numeric_features = numeric_features + ENHANCED_FEATURES
    feature_columns = numeric_features + ["Ticker"]

    split_summary = {}
    for split_name, frame in [
        ("train", train),
        ("validation", validation),
        ("test", test),
    ]:
        split_summary[split_name] = {
            "rows": int(len(frame)),
            "date_min": str(frame["Date"].min().date()),
            "date_max": str(frame["Date"].max().date()),
            "class_share": frame["target"].value_counts(normalize=True).to_dict(),
        }
    print(json.dumps(split_summary, indent=2), flush=True)

    numeric_pipeline = Pipeline(
        [("imputer", SimpleImputer(strategy="median"))]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=True),
            ),
        ]
    )
    preprocessor = ColumnTransformer(
        [
            ("numeric", numeric_pipeline, numeric_features),
            ("ticker", categorical_pipeline, ["Ticker"]),
        ]
    )
    print("Fitting preprocessing...", flush=True)
    transformed_train = preprocessor.fit_transform(train[feature_columns])
    transformed_validation = preprocessor.transform(validation[feature_columns])
    transformed_test = preprocessor.transform(test[feature_columns])

    if args.variant == "baseline":
        model_parameters = {
            "n_estimators": 300,
            "learning_rate": 0.05,
            "max_depth": 6,
            "min_child_weight": 5,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
        }
    else:
        model_parameters = {
            "n_estimators": 800,
            "learning_rate": 0.03,
            "max_depth": 4,
            "min_child_weight": 20,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.1,
            "reg_lambda": 5.0,
            "gamma": 0.05,
            "early_stopping_rounds": 60,
        }
    if args.n_estimators is not None:
        model_parameters["n_estimators"] = args.n_estimators
        if args.variant == "optimized" and args.n_estimators <= 60:
            model_parameters.pop("early_stopping_rounds", None)
    model = XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        tree_method="hist",
        random_state=42,
        n_jobs=-1,
        **model_parameters,
    )
    weights = None
    if args.class_weight in {"balanced", "sqrt_balanced"}:
        balanced_weights = compute_sample_weight(
            class_weight="balanced",
            y=train["target_encoded"].astype(int),
        )
        weights = (
            balanced_weights
            if args.class_weight == "balanced"
            else np.sqrt(balanced_weights)
        )
    print("Training XGBoost...", flush=True)
    fit_kwargs = {}
    if args.variant == "optimized":
        fit_kwargs["eval_set"] = [
            (transformed_validation, validation["target_encoded"].astype(int))
        ]
        fit_kwargs["verbose"] = 50
    model.fit(
        transformed_train,
        train["target_encoded"].astype(int),
        sample_weight=weights,
        **fit_kwargs,
    )

    results = {
        "config": {
            "variant": args.variant,
            "class_weight": args.class_weight,
            "horizon": args.horizon,
            "threshold": args.threshold,
            "label_mode": args.label_mode,
            "volatility_multiplier": args.volatility_multiplier,
            "train_start": args.train_start,
            "train_end": args.train_end,
            "validation_end": args.validation_end,
            "test_end": args.test_end,
            "feature_count_before_encoding": len(feature_columns),
            "model_parameters": model_parameters,
        },
        "splits": split_summary,
    }
    for split_name, transformed, frame in [
        ("validation", transformed_validation, validation),
        ("test", transformed_test, test),
    ]:
        predictions = model.predict(transformed)
        probabilities = model.predict_proba(transformed)
        results[split_name] = metric_summary(
            frame["target_encoded"].astype(int),
            predictions,
            probabilities,
        )
        print(
            split_name,
            json.dumps(
                {
                    key: results[split_name][key]
                    for key in ["accuracy", "balanced_accuracy", "macro_f1", "log_loss"]
                },
                indent=2,
            ),
            flush=True,
        )

    results["elapsed_seconds"] = time.time() - started
    experiment_name = f"{args.variant}_{args.class_weight}_{args.label_mode}"
    if args.train_start:
        experiment_name += f"_from_{args.train_start}"
    metrics_path = args.output_dir / f"metrics_{experiment_name}.json"
    metrics_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved metrics to {metrics_path}", flush=True)

    if args.save_model:
        joblib.dump(preprocessor, args.output_dir / f"preprocessor_{experiment_name}.joblib")
        model.save_model(args.output_dir / f"xgboost_{experiment_name}.json")


if __name__ == "__main__":
    main()
