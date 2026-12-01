from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from marketpulse.xgboost_experiment import add_stock_features, split_data


def test_next_day_label_uses_same_ticker_only():
    dates = pd.to_datetime(["2019-12-30", "2019-12-31", "2020-01-02"])
    records = []
    for ticker, prices in [("AAA", [100, 103, 103]), ("BBB", [100, 96, 100])]:
        for date, price in zip(dates, prices):
            records.append({
                "Date": date, "Ticker": ticker, "Adj Close": price,
                "Close": price, "Open": price, "High": price,
                "Low": price, "Volume": 1000, "Dividends": 0,
                "Stock Splits": 0,
            })
    frame = add_stock_features(pd.DataFrame(records), 1, 0.02, "fixed", 0.5)
    a = frame.loc[frame["Ticker"] == "AAA"].sort_values("Date")
    b = frame.loc[frame["Ticker"] == "BBB"].sort_values("Date")
    assert a["target"].tolist()[:2] == ["up", "stable"]
    assert b["target"].tolist()[:2] == ["down", "up"]
    assert pd.isna(a["target"].iloc[-1])
    assert a["target_date"].iloc[0] == dates[1]


def test_time_split_keeps_train_outcome_before_boundary():
    frame = pd.DataFrame({
        "Date": pd.to_datetime(["2019-12-31", "2020-01-02", "2021-12-31", "2022-01-03"]),
        "target_date": pd.to_datetime(["2020-01-02", "2020-01-03", "2022-01-03", "2022-01-04"]),
    })
    train, validation, test = split_data(frame, None, "2019-12-31", "2021-12-31")
    assert len(train) == 0  # The 2019-12-31 label is not known within training.
    assert len(validation) == 1
    assert len(test) == 1
