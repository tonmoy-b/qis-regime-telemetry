"""Automated causality (zero-lookahead) and mathematical bound tests for telemetry."""

import numpy as np
import pandas as pd
import pytest
from allocator import ERCCVXPYSolver, _ledoit_wolf_ann_cov, _safe_cholesky_lower, run_strategy_suite

from telemetry import compute_telemetry


def _synthetic_log_returns(n_days: int = 900, n_assets: int = 7, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2018-01-02", periods=n_days)
    data = rng.normal(0.0, 0.01, size=(n_days, n_assets))
    cols = [f"logret_A{i}" for i in range(n_assets)]
    return pd.DataFrame(data, index=dates, columns=cols)


def test_truncation_invariance_zero_lookahead() -> None:
    """Truncating future data must never change any historical telemetry output."""
    full_ret = _synthetic_log_returns(n_days=900)
    full_tel = compute_telemetry(full_ret, w_short=42, w_ref=126, pct_warmup=100)

    for cutoff in [350, 500, 750]:
        trunc_tel = compute_telemetry(
            full_ret.iloc[:cutoff], w_short=42, w_ref=126, pct_warmup=100
        )
        for col in ["d_js", "d_mjs", "d_js_pct", "d_mjs_pct"]:
            np.testing.assert_allclose(
                trunc_tel[col].to_numpy(),
                full_tel[col].iloc[:cutoff].to_numpy(),
                rtol=0.0,
                atol=1e-12,
                equal_nan=True,
                err_msg=f"Lookahead detected in {col} at cutoff={cutoff}",
            )


def test_divergence_and_percentile_bounds() -> None:
    """D_JS and D_MJS must lie strictly within [0, ln(2)], percentiles within [0, 1]."""
    ret = _synthetic_log_returns(n_days=700)
    tel = compute_telemetry(ret, w_short=42, w_ref=126, pct_warmup=100)

    ln2 = np.log(2.0) + 1e-9
    for col in ["d_js", "d_mjs"]:
        valid = tel[col].dropna()
        assert (valid >= 0.0).all() and (valid <= ln2).all()

    for col in ["d_js_pct", "d_mjs_pct"]:
        valid = tel[col].dropna()
        assert (valid >= 0.0).all() and (valid <= 1.0).all()


def test_erc_equal_risk_contributions() -> None:
    """Verify CVXPY Spinu ERC equalizes marginal risk contributions across all assets."""
    rng = np.random.default_rng(7)
    vols = np.array([0.18, 0.22, 0.14, 0.07, 0.16, 0.20]) / np.sqrt(252.0)
    raw = rng.normal(0.0, 1.0, size=(300, len(vols)))
    # Inject cross-asset correlation
    factor = rng.normal(0.0, 1.0, size=(300, 1))
    rets = (0.4 * factor + 0.6 * raw) * vols

    cov_ann = _ledoit_wolf_ann_cov(rets)
    L_factor = _safe_cholesky_lower(cov_ann)
    w = ERCCVXPYSolver(len(vols)).solve(cov_ann, L_factor)

    port_var = float(w @ cov_ann @ w)
    rc = w * (cov_ann @ w) / port_var
    np.testing.assert_allclose(rc, np.full(len(vols), 1.0 / len(vols)), atol=1e-4)
    assert np.isclose(w.sum(), 1.0, atol=1e-6) and np.all(w >= 0.0)


def test_allocator_end_to_end_truncation_invariance() -> None:
    """Truncating future market data must not alter any historical weight or net return."""
    rng = np.random.default_rng(123)
    n_days = 420
    dates = pd.bdate_range("2019-01-02", periods=n_days)
    assets = ["SPY", "EFA", "TLT", "IEF", "GLD", "DBC"]
    simple = rng.normal(0.0002, 0.01, size=(n_days, len(assets)))
    log_r = np.log1p(simple)

    mkt = pd.DataFrame(index=dates)
    for j, a in enumerate(assets):
        mkt[f"ret_{a}"] = simple[:, j]
        mkt[f"logret_{a}"] = log_r[:, j]
    mkt["RF"] = 0.02 / 252.0

    log_cols = [f"logret_{a}" for a in assets]
    full_tel = compute_telemetry(mkt[log_cols], w_short=21, w_ref=63, pct_warmup=40)
    full_res = run_strategy_suite(mkt, full_tel, cov_window=63, band_l1=0.05)

    cutoff = 300
    trunc_mkt = mkt.iloc[:cutoff]
    trunc_tel = compute_telemetry(trunc_mkt[log_cols], w_short=21, w_ref=63, pct_warmup=40)
    trunc_res = run_strategy_suite(trunc_mkt, trunc_tel, cov_window=63, band_l1=0.05)

    for key in ["Shrunk_MinVar", "Shrunk_ERC", "VolTarget_ERC", "ERC_Vol_Dual_DeadZone"]:
        trunc_idx = trunc_res[key].net_returns.index
        np.testing.assert_allclose(
            trunc_res[key].net_returns.to_numpy(),
            full_res[key].net_returns.loc[trunc_idx].to_numpy(),
            rtol=0.0,
            atol=1e-10,
            err_msg=f"Return lookahead detected in {key}",
        )
        np.testing.assert_allclose(
            trunc_res[key].weights.to_numpy(),
            full_res[key].weights.loc[trunc_idx].to_numpy(),
            rtol=0.0,
            atol=1e-8,
            err_msg=f"Weight lookahead detected in {key}",
        )