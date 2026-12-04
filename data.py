"""Download and align the 2007-2026 multi-asset ETF universe, VIX, and daily RF."""

from __future__ import annotations

import io
import re
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

ASSETS = ["SPY", "EFA", "TLT", "IEF", "GLD", "DBC"]
START_DATE = "2006-02-06"  # DBC inception date -> live percentiles by May 2008
DATA_DIR = Path("data")
FF_DAILY_URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    "F-F_Research_Data_Factors_daily_CSV.zip"
)


def _extract_close(raw: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    """Handle both single-index and MultiIndex columns returned by yfinance."""
    if isinstance(raw.columns, pd.MultiIndex):
        close = raw["Close"][tickers].copy()
    else:
        close = raw[["Close"]].rename(columns={"Close": tickers[0]}).copy()
    close.index = pd.to_datetime(close.index).tz_localize(None)
    return close.sort_index()


def fetch_french_rf() -> pd.Series:
    """Download Kenneth French daily risk-free rate (decimal daily return)."""
    with urllib.request.urlopen(FF_DAILY_URL, timeout=30) as resp:
        zf = zipfile.ZipFile(io.BytesIO(resp.read()))
        csv_name = [n for n in zf.namelist() if n.lower().endswith(".csv")][0]
        lines = zf.read(csv_name).decode("latin-1").splitlines()

    rows = []
    pattern = re.compile(r"^\s*(\d{8})\s*,")
    for line in lines:
        if pattern.match(line):
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 5:
                rows.append((parts[0], float(parts[4]) / 100.0))

    rf = pd.Series(
        data=[r[1] for r in rows],
        index=pd.to_datetime([r[0] for r in rows], format="%Y%m%d"),
        name="RF",
    ).sort_index()
    return rf


def fetch_irx_fallback(start: str) -> pd.Series:
    """Fallback daily risk-free rate from 13-week T-bill yield (^IRX)."""
    raw = yf.download("^IRX", start=start, auto_adjust=False, progress=False)
    irx = _extract_close(raw, ["^IRX"])["^IRX"].dropna()
    return ((irx / 100.0) / 252.0).rename("RF")


def build_dataset(start: str = START_DATE, end: str | None = None) -> pd.DataFrame:
    """Download, verify, and cache multi-asset prices, returns, VIX, and RF."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    raw_assets = yf.download(
        ASSETS, start=start, end=end, auto_adjust=True, progress=False
    )
    prices = _extract_close(raw_assets, ASSETS).dropna(how="any")

    raw_vix = yf.download(
        "^VIX", start=start, end=end, auto_adjust=False, progress=False
    )
    vix = _extract_close(raw_vix, ["^VIX"])["^VIX"].rename("VIX")

    try:
        rf = fetch_french_rf()
        rf_source = "Kenneth French Daily RF"
    except Exception as exc:
        print(f"[warn] Kenneth French download failed ({exc}); falling back to ^IRX.")
        rf = fetch_irx_fallback(start)
        rf_source = "^IRX fallback"

    # Strict backward alignment onto the ETF trading calendar (zero lookahead)
    cal = pd.DataFrame({"date": prices.index.astype("datetime64[ns]")})
    vix_df = (
        vix.dropna()
        .rename_axis("date")
        .reset_index(name="VIX")
    )
    vix_df["date"] = vix_df["date"].astype("datetime64[ns]")
    rf_df = (
        rf.dropna()
        .rename_axis("date")
        .reset_index(name="RF")
    )
    rf_df["date"] = rf_df["date"].astype("datetime64[ns]")
    vix_aligned = pd.merge_asof(
        cal, vix_df, on="date", direction="backward"
    ).set_index("date")["VIX"]
    rf_aligned = pd.merge_asof(
        cal, rf_df, on="date", direction="backward"
    ).set_index("date")["RF"]

    simple_ret = prices.pct_change().dropna(how="any")
    log_ret = np.log1p(simple_ret)

    # Sanity check against corrupted ticks or unadjusted splits
    max_abs_ret = float(simple_ret.abs().max().max())
    assert max_abs_ret < 0.50, f"Suspicious single-day return detected: {max_abs_ret:.2%}"

    df = pd.concat(
        [
            prices.loc[simple_ret.index].add_prefix("px_"),
            simple_ret.add_prefix("ret_"),
            log_ret.add_prefix("logret_"),
            vix_aligned.loc[simple_ret.index],
            rf_aligned.loc[simple_ret.index],
        ],
        axis=1,
    )

    out_path = DATA_DIR / "market_data.parquet"
    df.to_parquet(out_path)
    print(
        f"Saved {len(df)} trading days ({df.index[0].date()} to {df.index[-1].date()}) "
        f"-> {out_path} | RF source: {rf_source}"
    )
    return df


if __name__ == "__main__":
    build_dataset()