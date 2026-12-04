"""Strictly causal information-theoretic regime telemetry: marginal D_JS and Matrix D_MJS."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf


def _marginal_jsd_1d(short_x: np.ndarray, ref_x: np.ndarray, n_bins: int = 20) -> float:
    """Empirical 1D Jensen-Shannon Divergence in [0, ln(2)] over a shared trailing support."""
    combined = np.concatenate([short_x, ref_x])
    lo, hi = float(np.min(combined)), float(np.max(combined))
    if hi - lo < 1e-12:
        return 0.0

    edges = np.linspace(lo, hi, n_bins + 1)
    p, _ = np.histogram(short_x, bins=edges)
    q, _ = np.histogram(ref_x, bins=edges)

    # Laplace smoothing prevents log(0) while preserving exact [0, ln 2] bounds
    p = (p.astype(np.float64) + 1e-6)
    q = (q.astype(np.float64) + 1e-6)
    p /= p.sum()
    q /= q.sum()
    m = 0.5 * (p + q)

    jsd = 0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m))
    return float(max(0.0, jsd))


def _shrunk_density_matrix(window: np.ndarray) -> np.ndarray:
    """Compute unit-trace PSD density matrix rho = C_LW / N from standardized returns."""
    centered = window - window.mean(axis=0, keepdims=True)
    std = centered.std(axis=0, ddof=1, keepdims=True)
    std = np.where(std > 1e-12, std, 1.0)
    z = centered / std

    cov = LedoitWolf(assume_centered=True).fit(z).covariance_
    diag = np.sqrt(np.clip(np.diag(cov), 1e-12, None))
    corr = cov / np.outer(diag, diag)
    corr = 0.5 * (corr + corr.T)
    np.fill_diagonal(corr, 1.0)

    return corr / corr.shape[0]


def _von_neumann_entropy(rho: np.ndarray) -> float:
    """Spectral entropy S(rho) = -sum lambda_i ln(lambda_i) for unit-trace PSD matrix."""
    evals = np.linalg.eigvalsh(rho)
    evals = np.clip(evals, 0.0, None)
    total = evals.sum()
    if total <= 0.0:
        return 0.0
    evals /= total
    pos = evals[evals > 1e-12]
    return float(-np.sum(pos * np.log(pos)))


def matrix_jsd(short_win: np.ndarray, ref_win: np.ndarray) -> float:
    """Matrix Jensen-Shannon Divergence in [0, ln(2)] between two trailing correlation matrices."""
    rho_s = _shrunk_density_matrix(short_win)
    rho_r = _shrunk_density_matrix(ref_win)
    rho_m = 0.5 * (rho_s + rho_r)
    val = _von_neumann_entropy(rho_m) - 0.5 * (
        _von_neumann_entropy(rho_s) + _von_neumann_entropy(rho_r)
    )
    return float(max(0.0, val))


def causal_expanding_percentile(series: pd.Series, min_periods: int = 252) -> pd.Series:
    """Compute strictly causal expanding percentile rank in [0, 1] using only data <= t."""
    vals = series.to_numpy(dtype=np.float64)
    out = np.full(len(vals), np.nan, dtype=np.float64)
    valid_history: list[float] = []

    for i, x in enumerate(vals):
        if np.isnan(x):
            continue
        valid_history.append(x)
        if len(valid_history) >= min_periods:
            hist = np.asarray(valid_history, dtype=np.float64)
            out[i] = float(np.mean(hist <= x))

    return pd.Series(out, index=series.index, name=f"{series.name}_pct")


def compute_telemetry(
    log_returns: pd.DataFrame,
    w_short: int = 63,
    w_ref: int = 252,
    disjoint: bool = True,
    n_bins: int = 20,
    pct_warmup: int = 252,
) -> pd.DataFrame:
    """Compute daily D_JS, D_MJS, and causal expanding percentiles using only returns <= t."""
    arr = log_returns.to_numpy(dtype=np.float64)
    n_obs, n_assets = arr.shape
    start_idx = (w_short + w_ref - 1) if disjoint else (w_ref - 1)

    d_js = np.full(n_obs, np.nan, dtype=np.float64)
    d_mjs = np.full(n_obs, np.nan, dtype=np.float64)

    for t in range(start_idx, n_obs):
        short_win = arr[t - w_short + 1 : t + 1]
        if disjoint:
            ref_win = arr[t - w_short - w_ref + 1 : t - w_short + 1]
        else:
            ref_win = arr[t - w_ref + 1 : t + 1]

        d_js[t] = float(
            np.mean([_marginal_jsd_1d(short_win[:, j], ref_win[:, j], n_bins) for j in range(n_assets)])
        )
        d_mjs[t] = matrix_jsd(short_win, ref_win)

    out = pd.DataFrame({"d_js": d_js, "d_mjs": d_mjs}, index=log_returns.index)
    out["d_js_pct"] = causal_expanding_percentile(out["d_js"], min_periods=pct_warmup)
    out["d_mjs_pct"] = causal_expanding_percentile(out["d_mjs"], min_periods=pct_warmup)

    # Diagnostic reference series for Figure 1 (strictly trailing 63d SPY-IEF correlation)
    if {"logret_SPY", "logret_IEF"}.issubset(log_returns.columns):
        out["spy_ief_corr_63d"] = (
            log_returns["logret_SPY"].rolling(w_short).corr(log_returns["logret_IEF"])
        )
    return out


if __name__ == "__main__":
    df = pd.read_parquet("data/market_data.parquet")
    log_cols = [c for c in df.columns if c.startswith("logret_")]
    tel = compute_telemetry(df[log_cols])
    tel.to_parquet("data/telemetry.parquet")

    print("Telemetry summary (valid rows):", int(tel["d_mjs"].notna().sum()))
    for label, start, end in [
        ("2008 GFC (Lehman)", "2008-09-01", "2009-03-31"),
        ("2015-2016 Chop", "2015-08-01", "2016-06-30"),
        ("2020 Liquidity Shock", "2020-02-20", "2020-05-31"),
        ("2022 Inflation/Corr Flip", "2022-01-01", "2022-12-31"),
    ]:
        sub = tel.loc[start:end]
        print(
            f"{label:26s} | max D_JS={sub['d_js'].max():.4f} (pct={sub['d_js_pct'].max():.2f}) "
            f"| max D_MJS={sub['d_mjs'].max():.4f} (pct={sub['d_mjs_pct'].max():.2f})"
        )