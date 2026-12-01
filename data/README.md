# Input data

Put the two original CSVs in this folder. They are intentionally excluded from Git.

| File | Grain | Key fields | Notes |
| --- | --- | --- | --- |
| `master_stock_data.csv` | Ticker × trading date | `Date`, `Ticker`, `Adj Close`, `Close`, `Open`, `High`, `Low`, `Volume` | Also contains `Dividends` and `Stock Splits`. The next ticker observation supplies the label. |
| `stock_data.csv` | Market date | `dt`, `vix`, `sp500`, `djia`, `hsi`, `ads`, `us3m`, `joblessness`, `epu`, `GPRD` | Also has index volume and `prev_day`. Merged to stock rows by date. |

The provided files contain 2,219,678 stock rows and 8,597 macro rows (excluding headers). The stock CSV is about 243 MB. The source and redistribution licenses were not supplied; check them before sharing the data publicly.
