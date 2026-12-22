"""Overfitting defences: purged walk-forward, deflated Sharpe, PBO (CSCV), bootstrap CI, promotion gate."""
from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd
from scipy import stats

EULER = 0.5772156649

# Promotion thresholds (all must hold, out-of-sample, net of costs)
GATE = {
    "min_oos_trades": 150,
    "min_exp_r": 0.10,
    "min_pf": 1.20,
    "min_dsr": 0.90,
    "min_positive_fold_ratio": 0.60,
    "max_drawdown": 0.25,
    "max_pbo": 0.50,
    "min_boot_p5_ret": 0.0,
}


def deflated_sharpe(daily: pd.Series, n_trials: int, trial_sr_var: float) -> float:
    """Probability the true Sharpe exceeds the best-of-N-trials expectation (Bailey & Lopez de Prado)."""
    x = daily.dropna().to_numpy(float)
    t = len(x)
    if t < 30 or x.std(ddof=1) == 0:
        return 0.0
    sr = x.mean() / x.std(ddof=1)
    skew, kurt = stats.skew(x), stats.kurtosis(x, fisher=False)
    n = max(int(n_trials), 2)
    sr0 = math.sqrt(max(trial_sr_var, 1e-12)) * (
        (1 - EULER) * stats.norm.ppf(1 - 1.0 / n) + EULER * stats.norm.ppf(1 - 1.0 / (n * math.e))
    )
    denom = math.sqrt(max(1 - skew * sr + (kurt - 1) / 4.0 * sr**2, 1e-9))
    return float(stats.norm.cdf((sr - sr0) * math.sqrt(t - 1) / denom))


def pbo_cscv(returns: pd.DataFrame, splits: int = 10) -> float | None:
    """Probability of Backtest Overfitting via combinatorially symmetric CV. returns: T x N (config columns)."""
    r = returns.dropna(how="all").fillna(0.0)
    if r.shape[1] < 3 or r.shape[0] < splits * 5:
        return None
    blocks = np.array_split(np.arange(len(r)), splits)
    X = r.to_numpy()
    logits = []
    for combo in itertools.combinations(range(splits), splits // 2):
        tr = np.concatenate([blocks[i] for i in combo])
        te = np.concatenate([blocks[i] for i in range(splits) if i not in combo])
        def sh(a):
            sd = a.std(axis=0, ddof=1)
            return np.where(sd > 0, a.mean(axis=0) / np.where(sd > 0, sd, 1), -9)
        best = int(np.argmax(sh(X[tr])))
        rank = stats.rankdata(sh(X[te]))[best] / (X.shape[1] + 1)
        logits.append(math.log(rank / (1 - rank)))
    return float(np.mean(np.array(logits) <= 0))


def bootstrap_mean_ci(x: np.ndarray, n: int = 2000, seed: int = 11) -> tuple[float, float]:
    if len(x) < 10:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return float(np.percentile(means, 5)), float(np.percentile(means, 95))


def walk_forward(
    cfg_trades: dict[str, pd.DataFrame], start: pd.Timestamp, end: pd.Timestamp, *,
    min_train_years: float = 3.0, test_years: float = 1.0, embargo_days: int = 14, min_train_trades: int = 30,
) -> tuple[pd.DataFrame, list[dict]]:
    """Anchored walk-forward. Per fold: pick the config with best train t-stat, trade it on the unseen block.
    Train trades must have EXITED before (test_start - embargo): purged, so no label overlaps the test block."""
    folds: list[dict] = []
    oos: list[pd.DataFrame] = []
    t0 = start + pd.DateOffset(years=int(min_train_years)) + pd.DateOffset(months=int((min_train_years % 1) * 12))
    while t0 < end:
        t1 = min(t0 + pd.DateOffset(months=int(test_years * 12)), end + pd.Timedelta(days=1))
        best, best_t = None, -1e9
        for cid, tr in cfg_trades.items():
            train = tr[tr["exit_date"] < t0 - pd.Timedelta(days=embargo_days)]
            if len(train) < min_train_trades:
                continue
            x = train["net_ret"].to_numpy()
            tstat = x.mean() / (x.std(ddof=1) / math.sqrt(len(x))) if x.std(ddof=1) > 0 else -1e9
            if tstat > best_t:
                best, best_t = cid, tstat
        if best is not None:
            tr = cfg_trades[best]
            test = tr[(tr["entry_date"] >= t0) & (tr["entry_date"] < t1)].copy()
            test["cfg"] = best
            oos.append(test)
            folds.append({"test_from": str(t0.date()), "test_to": str((t1 - pd.Timedelta(days=1)).date()),
                          "chosen": best, "train_t": round(best_t, 2), "oos_trades": int(len(test)),
                          "oos_avg_ret_pct": round(float(test["net_ret"].mean() * 100), 3) if len(test) else 0.0})
        t0 = t1
    out = pd.concat(oos, ignore_index=True) if oos else pd.DataFrame()
    return out, folds


def promotion_verdict(m: dict) -> tuple[str, list[str]]:
    fails = []
    if m["oos_trades"] < GATE["min_oos_trades"]:
        fails.append(f"trades {m['oos_trades']} < {GATE['min_oos_trades']}")
    if m["exp_r"] < GATE["min_exp_r"]:
        fails.append(f"expectancy {m['exp_r']:.3f}R < {GATE['min_exp_r']}R")
    if m["pf"] < GATE["min_pf"]:
        fails.append(f"PF {m['pf']:.2f} < {GATE['min_pf']}")
    if m["dsr"] < GATE["min_dsr"]:
        fails.append(f"DSR {m['dsr']:.2f} < {GATE['min_dsr']}")
    if m["positive_fold_ratio"] < GATE["min_positive_fold_ratio"]:
        fails.append(f"positive folds {m['positive_fold_ratio']:.0%} < {GATE['min_positive_fold_ratio']:.0%}")
    if -m["max_dd"] > GATE["max_drawdown"]:
        fails.append(f"maxDD {m['max_dd']:.0%} beyond -{GATE['max_drawdown']:.0%}")
    if m["pbo"] is not None and m["pbo"] > GATE["max_pbo"]:
        fails.append(f"PBO {m['pbo']:.2f} > {GATE['max_pbo']}")
    if not (m["boot_p5_ret_pct"] > GATE["min_boot_p5_ret"]):
        fails.append(f"bootstrap 5th pct trade return {m['boot_p5_ret_pct']:.3f}% <= 0")
    if m.get("stress_exp_r", 1) <= 0:
        fails.append("edge vanishes with +50% costs")
    return ("PROMOTED" if not fails else "REJECTED"), fails
