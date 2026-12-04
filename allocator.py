"""Convex multi-asset portfolio allocators, causal telemetry gate, and L1 hysteresis engine."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cvxpy as cp
import numpy as np
import pandas as pd
from scipy.linalg import LinAlgError, cholesky
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

DATA_DIR = Path("data")
ANN_FACTOR = 252.0


def _ledoit_wolf_ann_cov(window: np.ndarray) -> np.ndarray:
    """Annualized Ledoit-Wolf shrunk covariance matrix, symmetrized and strictly PSD."""
    cov = LedoitWolf(assume_centered=False).fit(window).covariance_ * ANN_FACTOR
    cov = 0.5 * (cov + cov.T)
    return cov


def _safe_cholesky_lower(cov: np.ndarray) -> np.ndarray:
    """Compute lower-triangular Cholesky factor L (cov = L @ L.T) with minimal jitter."""
    n = cov.shape[0]
    jitter = 1e-10
    for _ in range(8):
        try:
            return cholesky(cov + jitter * np.eye(n), lower=True)
        except LinAlgError:
            jitter *= 10.0
    evals, evecs = np.linalg.eigh(cov)
    evals = np.clip(evals, 1e-8, None)
    cov_psd = (evecs * evals) @ evecs.T
    return cholesky(0.5 * (cov_psd + cov_psd.T), lower=True)


def _solve_min_var_scipy(cov_ann: np.ndarray) -> np.ndarray:
    """SciPy SLSQP fallback for long-only minimum variance."""
    n = cov_ann.shape[0]
    w0 = np.full(n, 1.0 / n)
    res = minimize(
        fun=lambda w: 0.5 * float(w @ cov_ann @ w),
        x0=w0,
        jac=lambda w: cov_ann @ w,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        options={"ftol": 1e-12, "maxiter": 200},
    )
    w = np.clip(res.x if res.success else w0, 0.0, None)
    return w / w.sum()


def _solve_erc_scipy(cov_ann: np.ndarray) -> np.ndarray:
    """SciPy L-BFGS-B fallback solving Spinu's convex log-barrier ERC formulation."""
    n = cov_ann.shape[0]
    diag_vol = np.sqrt(np.clip(np.diag(cov_ann), 1e-10, None))
    y0 = 1.0 / (diag_vol * np.sqrt(n))

    def obj(y: np.ndarray) -> float:
        return 0.5 * float(y @ cov_ann @ y) - float(np.mean(np.log(y)))

    def grad(y: np.ndarray) -> np.ndarray:
        return cov_ann @ y - 1.0 / (n * y)

    res = minimize(
        fun=obj,
        x0=y0,
        jac=grad,
        method="L-BFGS-B",
        bounds=[(1e-8, None)] * n,
        options={"ftol": 1e-14, "gtol": 1e-10, "maxiter": 300},
    )
    y = np.clip(res.x if res.success else y0, 1e-8, None)
    return y / y.sum()


class MinVarCVXPYSolver:
    """Compiled DPP CVXPY solver for long-only Ledoit-Wolf Minimum Variance."""

    def __init__(self, n_assets: int) -> None:
        self.n = n_assets
        self.L = cp.Parameter((n_assets, n_assets))
        self.w = cp.Variable(n_assets)
        objective = cp.Minimize(0.5 * cp.sum_squares(self.L.T @ self.w))
        constraints = [cp.sum(self.w) == 1.0, self.w >= 0.0]
        self.problem = cp.Problem(objective, constraints)

    def solve(self, cov_ann: np.ndarray, L_factor: np.ndarray) -> np.ndarray:
        self.L.value = L_factor
        for solver in (cp.CLARABEL, cp.OSQP, cp.SCS):
            try:
                self.problem.solve(solver=solver, warm_start=True)
                if (
                    self.problem.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE)
                    and self.w.value is not None
                ):
                    w = np.clip(np.asarray(self.w.value, dtype=np.float64), 0.0, None)
                    if w.sum() > 1e-8:
                        return w / w.sum()
            except Exception:
                continue
        return _solve_min_var_scipy(cov_ann)


class ERCCVXPYSolver:
    """Compiled DPP CVXPY solver for Spinu's convex Equal Risk Contribution (ERC)."""

    def __init__(self, n_assets: int) -> None:
        self.n = n_assets
        self.L = cp.Parameter((n_assets, n_assets))
        self.y = cp.Variable(n_assets, pos=True)
        objective = cp.Minimize(
            0.5 * cp.sum_squares(self.L.T @ self.y) - (1.0 / n_assets) * cp.sum(cp.log(self.y))
        )
        self.problem = cp.Problem(objective)

    def solve(self, cov_ann: np.ndarray, L_factor: np.ndarray) -> np.ndarray:
        self.L.value = L_factor
        for solver in (cp.CLARABEL, cp.SCS):
            try:
                self.problem.solve(solver=solver, warm_start=True)
                if (
                    self.problem.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE)
                    and self.y.value is not None
                ):
                    y = np.asarray(self.y.value, dtype=np.float64)
                    if np.all(y > 1e-10) and np.isfinite(y).all():
                        return y / y.sum()
            except Exception:
                continue
        return _solve_erc_scipy(cov_ann)


def telemetry_risk_multiplier(
    d_js_pct: np.ndarray,
    d_mjs_pct: np.ndarray,
    signal_mode: str = "dual_blend",
    tau_low: float = 0.80,
    tau_high: float = 0.95,
    floor_scale: float = 0.25,
) -> np.ndarray:
    """Map causal telemetry percentiles in [0, 1] smoothly to risk budget in [floor_scale, 1]."""
    if signal_mode == "js_only":
        score = d_js_pct
    elif signal_mode == "mjs_only":
        score = d_mjs_pct
    elif signal_mode == "dual_max":
        score = np.maximum(d_js_pct, d_mjs_pct)
    elif signal_mode == "dual_blend":
        score = 0.5 * (d_js_pct + d_mjs_pct)
    else:
        raise ValueError(f"Unknown signal_mode: {signal_mode}")

    ramp = np.clip((score - tau_low) / max(tau_high - tau_low, 1e-8), 0.0, 1.0)
    mult = 1.0 - (1.0 - floor_scale) * ramp
    return np.where(np.isfinite(mult), mult, 1.0)


def apply_l1_deadzone(
    w_pre: np.ndarray, w_target: np.ndarray, band_l1: float
) -> np.ndarray:
    """L1 hysteresis dead-zone: hold inside ball ||delta||_1 <= band_l1, else trade to boundary."""
    if band_l1 <= 0.0:
        return w_target.copy()
    delta = w_target - w_pre
    l1_norm = float(np.sum(np.abs(delta)))
    if l1_norm <= band_l1:
        return w_pre.copy()
    step = 1.0 - (band_l1 / l1_norm)
    return w_pre + step * delta


@dataclass
class BacktestResult:
    net_returns: pd.Series
    gross_returns: pd.Series
    turnover: pd.Series  # daily two-way risky notional traded (sum |w_new - w_pre|)
    weights: pd.DataFrame  # end-of-day post-trade weights held into t+1


def simulate_portfolio(
    target_weights: pd.DataFrame,
    simple_returns: pd.DataFrame,
    rf: pd.Series,
    cost_bps: float = 10.0,
    band_l1: float = 0.0,
) -> BacktestResult:
    """Strictly causal t+1 execution backtest with drifted weights and L1 hysteresis."""
    idx = target_weights.index
    w_tgt = target_weights.to_numpy(dtype=np.float64)
    rets = simple_returns.loc[idx].to_numpy(dtype=np.float64)
    rf_arr = rf.loc[idx].to_numpy(dtype=np.float64)

    n_days, n_assets = w_tgt.shape
    cost_rate = cost_bps * 1e-4

    gross_ret = np.zeros(n_days, dtype=np.float64)
    net_ret = np.zeros(n_days, dtype=np.float64)
    turnover = np.zeros(n_days, dtype=np.float64)
    held_w = np.zeros((n_days, n_assets), dtype=np.float64)

    # Initialize weights at close of day 0 (held into day 1); return accounting starts day 1
    w_prev = w_tgt[0].copy()
    held_w[0] = w_prev
    gross_ret[0] = rf_arr[0]
    net_ret[0] = rf_arr[0]

    for t in range(1, n_days):
        # 1. Earn day-t return from weights chosen at close of day t-1 (strict t+1 lag)
        g_ret = rf_arr[t] + float(np.dot(w_prev, rets[t] - rf_arr[t]))

        # 2. Compute drifted pre-trade weights at close of day t
        w_pre = w_prev * (1.0 + rets[t]) / max(1.0 + g_ret, 1e-8)

        # 3. Apply L1 hysteresis dead-zone against day-t causal target weights
        w_new = apply_l1_deadzone(w_pre, w_tgt[t], band_l1=band_l1)

        # 4. Deduct proportional transaction costs on two-way risky notional traded
        trd = float(np.sum(np.abs(w_new - w_pre)))
        n_ret = g_ret - cost_rate * trd

        gross_ret[t] = g_ret
        net_ret[t] = n_ret
        turnover[t] = trd
        held_w[t] = w_new
        w_prev = w_new

    # Drop day-0 initialization row so every series reflects live out-of-sample trading
    live_idx = idx[1:]
    return BacktestResult(
        net_returns=pd.Series(net_ret[1:], index=live_idx, name="net_ret"),
        gross_returns=pd.Series(gross_ret[1:], index=live_idx, name="gross_ret"),
        turnover=pd.Series(turnover[1:], index=live_idx, name="turnover"),
        weights=pd.DataFrame(held_w[1:], index=live_idx, columns=target_weights.columns),
    )


def precompute_base_weights(
    simple_returns: pd.DataFrame,
    valid_index: pd.DatetimeIndex,
    cov_window: int = 126,
    target_vol: float = 0.10,
    max_leverage: float = 1.50,
) -> dict[str, pd.DataFrame]:
    """Compute causal daily target weights for all 5 institutional benchmarks in one pass."""
    assets = list(simple_returns.columns)
    n_assets = len(assets)
    full_arr = simple_returns.to_numpy(dtype=np.float64)
    loc_map = {dt: pos for pos, dt in enumerate(simple_returns.index)}

    minvar_solver = MinVarCVXPYSolver(n_assets)
    erc_solver = ERCCVXPYSolver(n_assets)

    n_eval = len(valid_index)
    w_6040 = np.zeros((n_eval, n_assets), dtype=np.float64)
    w_invvol = np.zeros((n_eval, n_assets), dtype=np.float64)
    w_minvar = np.zeros((n_eval, n_assets), dtype=np.float64)
    w_erc = np.zeros((n_eval, n_assets), dtype=np.float64)
    w_vol_erc = np.zeros((n_eval, n_assets), dtype=np.float64)

    if "SPY" in assets and "IEF" in assets:
        w_6040[:, assets.index("SPY")] = 0.60
        w_6040[:, assets.index("IEF")] = 0.40
    else:
        w_6040[:, :] = 1.0 / n_assets

    for i, dt in enumerate(valid_index):
        pos = loc_map[dt]
        if pos < cov_window - 1:
            raise ValueError(f"Insufficient trailing history before {dt} for cov_window={cov_window}")

        win = full_arr[pos - cov_window + 1 : pos + 1]
        cov_ann = _ledoit_wolf_ann_cov(win)
        L_factor = _safe_cholesky_lower(cov_ann)

        # Benchmark 2: Inverse Volatility
        vols = np.sqrt(np.clip(np.diag(cov_ann), 1e-10, None))
        iv = 1.0 / vols
        w_invvol[i] = iv / iv.sum()

        # Benchmark 3: Ledoit-Wolf Shrunk Minimum Variance (CVXPY DPP)
        w_minvar[i] = minvar_solver.solve(cov_ann, L_factor)

        # Benchmark 4: Ledoit-Wolf Shrunk ERC (CVXPY DPP)
        erc = erc_solver.solve(cov_ann, L_factor)
        w_erc[i] = erc

        # Benchmark 5: Univariate Volatility-Targeted ERC
        erc_vol = float(np.sqrt(max(erc @ cov_ann @ erc, 1e-10)))
        lev = min(target_vol / erc_vol, max_leverage)
        w_vol_erc[i] = lev * erc

    return {
        "60_40": pd.DataFrame(w_6040, index=valid_index, columns=assets),
        "Inv_Vol": pd.DataFrame(w_invvol, index=valid_index, columns=assets),
        "Shrunk_MinVar": pd.DataFrame(w_minvar, index=valid_index, columns=assets),
        "Shrunk_ERC": pd.DataFrame(w_erc, index=valid_index, columns=assets),
        "VolTarget_ERC": pd.DataFrame(w_vol_erc, index=valid_index, columns=assets),
    }


def run_strategy_suite(
    market_df: pd.DataFrame,
    telemetry_df: pd.DataFrame,
    cov_window: int = 126,
    target_vol: float = 0.10,
    max_leverage: float = 1.50,
    tau_low: float = 0.80,
    tau_high: float = 0.95,
    floor_scale: float = 0.25,
    band_l1: float = 0.08,
    cost_bps: float = 10.0,
) -> dict[str, BacktestResult]:
    """Run all 5 benchmarks plus telemetry-gated ERC ablation variants on identical dates."""
    ret_cols = [c for c in market_df.columns if c.startswith("ret_")]
    simple_ret = market_df[ret_cols].rename(columns=lambda c: c.replace("ret_", ""))
    rf = market_df["RF"]

    # Common out-of-sample start date where covariance and both telemetry percentiles are live
    valid_mask = telemetry_df["d_js_pct"].notna() & telemetry_df["d_mjs_pct"].notna()
    valid_idx = telemetry_df.index[valid_mask]
    min_cov_date = simple_ret.index[cov_window - 1]
    valid_idx = valid_idx[valid_idx >= min_cov_date]

    base_targets = precompute_base_weights(
        simple_ret, valid_idx, cov_window=cov_window, target_vol=target_vol, max_leverage=max_leverage
    )

    d_js_pct = telemetry_df.loc[valid_idx, "d_js_pct"].to_numpy(dtype=np.float64)
    d_mjs_pct = telemetry_df.loc[valid_idx, "d_mjs_pct"].to_numpy(dtype=np.float64)
    vol_erc_w = base_targets["VolTarget_ERC"]

    results: dict[str, BacktestResult] = {}

    # Benchmarks 1-5 
    for name, tgt in base_targets.items():
        results[name] = simulate_portfolio(tgt, simple_ret, rf, cost_bps=cost_bps, band_l1=0.0)

    results["VolTarget_ERC_DeadZone"] = simulate_portfolio(
        vol_erc_w, simple_ret, rf, cost_bps=cost_bps, band_l1=band_l1
    )

    # Telemetry-Gated Ablations 
    ablation_specs = [
        ("ERC_Vol_JS_Raw", "js_only", 0.0),
        ("ERC_Vol_MJS_Raw", "mjs_only", 0.0),
        ("ERC_Vol_MJS_DeadZone", "mjs_only", band_l1),
        ("ERC_Vol_Dual_Raw", "dual_blend", 0.0),
        ("ERC_Vol_Dual_DeadZone", "dual_blend", band_l1),
        ("ERC_Vol_Max_DeadZone", "dual_max", band_l1),
    ]
    
    for name, mode, band in ablation_specs:
        mult = telemetry_risk_multiplier(
            d_js_pct, d_mjs_pct, signal_mode=mode,
            tau_low=tau_low, tau_high=tau_high, floor_scale=floor_scale,
        )
        gated_tgt = vol_erc_w.mul(mult, axis=0)
        results[name] = simulate_portfolio(
            gated_tgt, simple_ret, rf, cost_bps=cost_bps, band_l1=band
        )

    return results


def _quick_summary(results: dict[str, BacktestResult], rf: pd.Series) -> pd.DataFrame:
    """Print compact verification metrics (full Lo SE / DSR / CVaR live in diagnostics.py)."""
    rows = []
    for name, res in results.items():
        r = res.net_returns
        ex = r - rf.loc[r.index]
        ann_ret = float((1.0 + r).prod() ** (ANN_FACTOR / len(r)) - 1.0)
        ann_vol = float(r.std(ddof=1) * np.sqrt(ANN_FACTOR))
        sharpe = float((ex.mean() / max(ex.std(ddof=1), 1e-12)) * np.sqrt(ANN_FACTOR))
        eq = (1.0 + r).cumprod()
        max_dd = float((eq / eq.cummax() - 1.0).min())
        q05 = float(np.quantile(r, 0.05))
        cvar95 = float(-r[r <= q05].mean())
        ann_to = float(res.turnover.mean() * ANN_FACTOR)  # two-way annual turnover
        rows.append(
            {
                "Strategy": name,
                "AnnRet%": round(ann_ret * 100, 2),
                "AnnVol%": round(ann_vol * 100, 2),
                "Sharpe": round(sharpe, 2),
                "MaxDD%": round(max_dd * 100, 2),
                "CVaR95_d%": round(cvar95 * 100, 2),
                "Turn2W_x": round(ann_to, 2),
            }
        )
    return pd.DataFrame(rows).set_index("Strategy")


if __name__ == "__main__":
    mkt = pd.read_parquet(DATA_DIR / "market_data.parquet")
    tel = pd.read_parquet(DATA_DIR / "telemetry.parquet")

    suite = run_strategy_suite(mkt, tel, cost_bps=10.0, band_l1=0.08)

    net_df = pd.DataFrame({k: v.net_returns for k, v in suite.items()})
    to_df = pd.DataFrame({k: v.turnover for k, v in suite.items()})
    net_df.to_parquet(DATA_DIR / "strategy_returns_10bps.parquet")
    to_df.to_parquet(DATA_DIR / "strategy_turnover.parquet")
    suite["ERC_Vol_Dual_DeadZone"].weights.to_parquet(DATA_DIR / "gated_erc_weights.parquet")

    print(
        f"Live OOS window: {net_df.index[0].date()} to {net_df.index[-1].date()} "
        f"({len(net_df)} trading days, 10 bps cost)\n"
    )
    print(_quick_summary(suite, mkt["RF"]).to_string())