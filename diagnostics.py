"""Institutional diagnostics, Lo (2002) HAC Sharpe SE, DSR, regime attribution, and cost sweeps."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

from allocator import ANN_FACTOR, BacktestResult, run_strategy_suite

DATA_DIR = Path("data")
TABLE_DIR = Path("outputs/tables")
EULER_GAMMA = 0.5772156649015329

REGIME_WINDOWS = [
    ("2008_GFC", "2008-06-01", "2009-03-31"),
    ("2015_2016_Chop", "2015-08-01", "2016-06-30"),
    ("2018_VolShock", "2018-01-26", "2018-12-31"),
    ("2020_COVID", "2020-02-19", "2020-05-31"),
    ("2022_InflationFlip", "2022-01-01", "2022-12-31"),
]


def lo_hac_sharpe_se(excess_ret: np.ndarray, max_lag: int = 10) -> float:
    """Lo (2002) GMM/Newey-West autocorrelation- and non-normality-adjusted annualized Sharpe SE."""
    r = np.asarray(excess_ret, dtype=np.float64)
    n = len(r)
    if n < max_lag + 5:
        return np.nan

    mu = float(np.mean(r))
    centered = r - mu
    var = float(np.mean(centered**2))
    sigma = float(np.sqrt(max(var, 1e-16)))

    # Moment matrix g_t = [r_t - mu, (r_t - mu)^2 - sigma^2]
    g = np.column_stack([centered, centered**2 - var])
    omega = (g.T @ g) / n
    for lag in range(1, max_lag + 1):
        weight = 1.0 - lag / (max_lag + 1.0)
        gamma_k = (g[lag:].T @ g[:-lag]) / n
        omega += weight * (gamma_k + gamma_k.T)

    # Gradient of f(mu, var) = sqrt(252) * mu / sqrt(var)
    grad = np.sqrt(ANN_FACTOR) * np.array([1.0 / sigma, -mu / (2.0 * sigma**3)])
    asymp_var = float(grad @ omega @ grad) / n
    return float(np.sqrt(max(asymp_var, 0.0)))


def deflated_sharpe_ratio(
    excess_ret: np.ndarray, trial_daily_sharpes: list[float]
) -> float:
    """Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio in [0, 1] at daily frequency."""
    r = np.asarray(excess_ret, dtype=np.float64)
    n = len(r)
    n_trials = len(trial_daily_sharpes)
    if n < 30:
        return np.nan

    sr_d = float(np.mean(r) / max(np.std(r, ddof=1), 1e-12))
    g3 = float(skew(r, bias=False))
    g4 = float(kurtosis(r, fisher=False, bias=False))  # raw kurtosis (Normal = 3)

    if n_trials > 1:
        sr_var = float(np.var(trial_daily_sharpes, ddof=1))
        z1 = float(norm.ppf(1.0 - 1.0 / n_trials))
        z2 = float(norm.ppf(1.0 - 1.0 / (n_trials * np.e)))
        sr0 = float(np.sqrt(max(sr_var, 0.0)) * ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2))
    else:
        sr0 = 0.0

    denom_sq = 1.0 - g3 * sr_d + ((g4 - 1.0) / 4.0) * (sr_d**2)
    denom = float(np.sqrt(max(denom_sq, 1e-12)))
    z_stat = (sr_d - sr0) * np.sqrt(n - 1.0) / denom
    return float(norm.cdf(z_stat))


def max_drawdown_and_recovery(returns: pd.Series) -> tuple[float, int]:
    """Return (max_drawdown, longest_underwater_days)."""
    eq = (1.0 + returns).cumprod()
    peaks = eq.cummax()
    dd = eq / peaks - 1.0
    max_dd = float(dd.min())

    underwater = dd < -1e-12
    longest, current = 0, 0
    for flag in underwater.to_numpy():
        if flag:
            current += 1
            if current > longest:
                longest = current
        else:
            current = 0
    return max_dd, int(longest)


def compute_metrics_row(
    name: str,
    res: BacktestResult,
    rf: pd.Series,
    trial_daily_sharpes: list[float],
) -> dict[str, float | int | str]:
    """Compute institutional performance and tail-risk metrics for one strategy."""
    r = res.net_returns
    ex = r - rf.loc[r.index]
    n = len(r)

    ann_ret = float((1.0 + r).prod() ** (ANN_FACTOR / n) - 1.0)
    ann_vol = float(r.std(ddof=1) * np.sqrt(ANN_FACTOR))
    sr_ann = float((ex.mean() / max(ex.std(ddof=1), 1e-12)) * np.sqrt(ANN_FACTOR))
    lo_se = lo_hac_sharpe_se(ex.to_numpy())
    dsr = deflated_sharpe_ratio(ex.to_numpy(), trial_daily_sharpes)

    downside = np.minimum(ex.to_numpy(), 0.0)
    down_dev = float(np.sqrt(np.mean(downside**2)) * np.sqrt(ANN_FACTOR))
    sortino = float((ex.mean() * ANN_FACTOR) / max(down_dev, 1e-12))

    max_dd, max_uw_days = max_drawdown_and_recovery(r)
    q05 = float(np.quantile(r, 0.05))
    q01 = float(np.quantile(r, 0.01))
    cvar95 = float(-r[r <= q05].mean())
    cvar99 = float(-r[r <= q01].mean())
    ann_to = float(res.turnover.mean() * ANN_FACTOR)

    return {
        "Strategy": name,
        "AnnRet_%": round(ann_ret * 100.0, 2),
        "AnnVol_%": round(ann_vol * 100.0, 2),
        "Sharpe": round(sr_ann, 3),
        "Lo_SE": round(lo_se, 3),
        "DSR": round(dsr, 3),
        "Sortino": round(sortino, 3),
        "MaxDD_%": round(max_dd * 100.0, 2),
        "MaxUW_Days": max_uw_days,
        "CVaR95_d_%": round(cvar95 * 100.0, 2),
        "CVaR99_d_%": round(cvar99 * 100.0, 2),
        "Turn2W_x": round(ann_to, 2),
    }


def build_table1_full_sample(
    suite: dict[str, BacktestResult], rf: pd.Series
) -> pd.DataFrame:
    """Table 1: Full-sample net performance with Lo HAC Sharpe SE and DSR across all trials."""
    trial_daily_srs = []
    for res in suite.values():
        ex = res.net_returns - rf.loc[res.net_returns.index]
        trial_daily_srs.append(float(ex.mean() / max(ex.std(ddof=1), 1e-12)))

    rows = [
        compute_metrics_row(name, res, rf, trial_daily_srs)
        for name, res in suite.items()
    ]
    return pd.DataFrame(rows).set_index("Strategy")


def build_table2_regime_attribution(
    suite: dict[str, BacktestResult], rf: pd.Series
) -> pd.DataFrame:
    """Table 2: Cumulative return, MaxDD, and daily 95% CVaR across crisis & calm regimes."""
    key_strategies = [
        "60_40",
        "Shrunk_ERC",
        "VolTarget_ERC",
        "VolTarget_ERC_DeadZone",
        "ERC_Vol_JS_Raw",
        "ERC_Vol_MJS_Raw",
        "ERC_Vol_MJS_DeadZone",
        "ERC_Vol_Dual_DeadZone",
    ]
    key_strategies = [s for s in key_strategies if s in suite]

    idx = next(iter(suite.values())).net_returns.index
    crisis_mask = pd.Series(False, index=idx)
    slices: list[tuple[str, pd.DatetimeIndex]] = []

    for label, start, end in REGIME_WINDOWS:
        sub_idx = idx[(idx >= start) & (idx <= end)]
        if len(sub_idx) > 10:
            slices.append((label, sub_idx))
            crisis_mask.loc[sub_idx] = True

    slices.append(("Calm_NonCrisis", idx[~crisis_mask]))

    rows = []
    for reg_name, sub_idx in slices:
        for strat in key_strategies:
            r = suite[strat].net_returns.loc[sub_idx]
            ex = r - rf.loc[sub_idx]
            cum_ret = float((1.0 + r).prod() - 1.0)
            ann_vol = float(r.std(ddof=1) * np.sqrt(ANN_FACTOR))
            sr = float((ex.mean() / max(ex.std(ddof=1), 1e-12)) * np.sqrt(ANN_FACTOR))
            mdd, _ = max_drawdown_and_recovery(r)
            q05 = float(np.quantile(r, 0.05))
            cvar95 = float(-r[r <= q05].mean())
            rows.append(
                {
                    "Regime": reg_name,
                    "Days": len(sub_idx),
                    "Strategy": strat,
                    "CumRet_%": round(cum_ret * 100.0, 2),
                    "AnnVol_%": round(ann_vol * 100.0, 2),
                    "Sharpe": round(sr, 2),
                    "MaxDD_%": round(mdd * 100.0, 2),
                    "CVaR95_d_%": round(cvar95 * 100.0, 2),
                }
            )
    return pd.DataFrame(rows)


def build_table3_cost_sweep(
    mkt: pd.DataFrame,
    tel: pd.DataFrame,
    costs_bps: tuple[float, ...] = (0.0, 5.0, 10.0, 15.0, 30.0),
    band_l1: float = 0.08,
) -> pd.DataFrame:
    """Table 3: Net Sharpe & AnnRet across transaction cost assumptions (0 to 30 bps)."""
    rf = mkt["RF"]
    records: dict[str, dict[str, float]] = {}

    for c in costs_bps:
        suite_c = run_strategy_suite(mkt, tel, cost_bps=c, band_l1=band_l1)
        for name, res in suite_c.items():
            r = res.net_returns
            ex = r - rf.loc[r.index]
            sr = float((ex.mean() / max(ex.std(ddof=1), 1e-12)) * np.sqrt(ANN_FACTOR))
            records.setdefault(name, {})[f"SR_{int(c)}bps"] = round(sr, 3)
            if c == 10.0:
                records[name]["Turn2W_x"] = round(float(res.turnover.mean() * ANN_FACTOR), 2)

    df = pd.DataFrame.from_dict(records, orient="index")
    df.index.name = "Strategy"
    return df


if __name__ == "__main__":
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    mkt = pd.read_parquet(DATA_DIR / "market_data.parquet")
    tel = pd.read_parquet(DATA_DIR / "telemetry.parquet")

    suite_10 = run_strategy_suite(mkt, tel, cost_bps=10.0, band_l1=0.08)

    t1 = build_table1_full_sample(suite_10, mkt["RF"])
    t2 = build_table2_regime_attribution(suite_10, mkt["RF"])
    t3 = build_table3_cost_sweep(mkt, tel)

    t1.to_csv(TABLE_DIR / "table1_full_sample_10bps.csv")
    t2.to_csv(TABLE_DIR / "table2_regime_attribution_10bps.csv", index=False)
    t3.to_csv(TABLE_DIR / "table3_cost_sweep.csv")

    print("\n=== TABLE 1: FULL-SAMPLE NET PERFORMANCE (10 bps) ===")
    print(t1.to_string())

    print("\n=== TABLE 2 (KEY CRISES): 2020 COVID vs. 2022 INFLATION FLIP ===")
    focus = t2[t2["Regime"].isin(["2008_GFC", "2020_COVID", "2022_InflationFlip", "2015_2016_Chop"])]
    print(focus.to_string(index=False))

    print("\n=== TABLE 3: TRANSACTION COST SWEEP (NET SHARPE) ===")
    print(t3.to_string())