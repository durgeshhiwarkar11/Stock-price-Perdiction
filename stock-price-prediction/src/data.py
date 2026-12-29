"""Data loading, cleaning and feature engineering."""
import numpy as np
import pandas as pd

FEATURES = ["return_1d", "return_5d", "ma_ratio_10", "ma_ratio_50",
            "volatility_10", "rsi_14", "range_pct", "volume_change"]


def make_sample_data(days=1500, seed=42):
    """Synthetic OHLCV data (random walk) so the project runs offline."""
    rng = np.random.default_rng(seed)
    close = 1000 * np.exp(np.cumsum(rng.normal(0.0004, 0.015, days)))
    open_ = close * (1 + rng.normal(0, 0.005, days))
    return pd.DataFrame({
        "Date": pd.bdate_range("2019-01-01", periods=days),
        "Open": open_,
        "High": np.maximum(open_, close) * (1 + rng.uniform(0, 0.01, days)),
        "Low": np.minimum(open_, close) * (1 - rng.uniform(0, 0.01, days)),
        "Close": close,
        "Volume": rng.integers(1_000_000, 5_000_000, days),
    })


def load_data(csv=None, ticker=None):
    if csv:
        df = pd.read_csv(csv)
    elif ticker:
        import yfinance as yf
        df = yf.download(ticker, period="8y", auto_adjust=True, progress=False)
        if df.empty:
            raise SystemExit(f"No data downloaded for {ticker!r}.")
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.reset_index()
    else:
        print("No --csv or --ticker given: using SYNTHETIC data.")
        df = make_sample_data()
    return clean(df)


def clean(df):
    cols = ["Date", "Open", "High", "Low", "Close", "Volume"]
    missing = set(cols) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    df = df[cols].copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df[cols[1:]] = df[cols[1:]].apply(pd.to_numeric, errors="coerce")
    df = df.dropna(subset=["Date", "Close"]).drop_duplicates("Date").sort_values("Date")
    df[cols[1:]] = df[cols[1:]].ffill()  # forward fill only: no future values
    return df.dropna().reset_index(drop=True)


def add_features(df):
    """Features use data up to day t; target is the return on day t+1."""
    d = df.copy()
    close = d["Close"]
    d["return_1d"] = close.pct_change()
    d["return_5d"] = close.pct_change(5)
    d["ma_ratio_10"] = close / close.rolling(10).mean() - 1
    d["ma_ratio_50"] = close / close.rolling(50).mean() - 1
    d["volatility_10"] = d["return_1d"].rolling(10).std()
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = -delta.clip(upper=0).rolling(14).mean()
    d["rsi_14"] = 100 * gain / (gain + loss)
    d["range_pct"] = (d["High"] - d["Low"]) / close
    d["volume_change"] = d["Volume"].pct_change()
    d["target"] = close.shift(-1) / close - 1
    return d.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
