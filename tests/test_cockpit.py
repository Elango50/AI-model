"""Automated unit & integration test suite (stdlib unittest — zero blocked binaries)."""
from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from core import clock
from core.config import load_settings, load_universe, kotak_creds_status
from core.edge_lab import run_edge_lab
from core.engine import CockpitEngine
from core.indicators import enrich_bars, evaluate_symbol
from core.ml_filter import MetaFilter
from core.ml_train import brier_np, fit_gbstump, fit_logreg, predict_model, roc_auc_np
from core.risk import estimate_charges, pre_trade_check
from core.safety import InstanceLock, load_state_file, run_preflight_checks, save_state_atomic
from core.storage import DuckStore
from feeds.bar_builder import BarBuilder


def _synthetic_bars(n: int = 40, start_px: float = 1000.0, trend: float = 0.001) -> pd.DataFrame:
    ts0 = pd.Timestamp("2026-12-18 09:15:00")
    rows = []
    px = start_px
    for i in range(n):
        o = px
        c = o * (1.0 + trend)
        h = max(o, c) * 1.001
        lo = min(o, c) * 0.999
        rows.append(
            {
                "trade_date": "2026-12-18",
                "ts": ts0 + pd.Timedelta(minutes=i),
                "symbol": "TEST",
                "open": o,
                "high": h,
                "low": lo,
                "close": c,
                "volume": 10000.0 + i * 300.0,
                "prev_close": start_px,
            }
        )
        px = c
    return pd.DataFrame(rows)


class TestCockpitCore(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.settings = load_settings()
        cls.universe = load_universe()
        # Anchor verified online IST clock to a deterministic weekday trading timestamp (2026-12-18 11:00 IST)
        ts_ist = pd.Timestamp("2026-12-18 11:00:00", tz="Asia/Kolkata")
        clock._install_for_tests(ts_ist.timestamp())

    def test_universe_and_secret_free_status(self) -> None:
        symbols = [item.symbol for item in self.universe]
        self.assertEqual(len(symbols), 100)
        self.assertEqual(len(symbols), len(set(symbols)))
        self.assertIn("ABB", symbols)
        self.assertIn("ZYDUSLIFE", symbols)
        self.assertNotIn("HEROMOTOCO", symbols)
        self.assertNotIn("INDUSINDBK", symbols)

        legacy_universe = load_universe(Path(__file__).resolve().parents[1] / "config" / "nifty50.yaml")
        self.assertEqual(len(legacy_universe), 50)
        st = kotak_creds_status()
        self.assertEqual(set(st.keys()), {"configured", "missing", "environment", "auto_totp_available"})

    def test_meta_filter_rejects_artifact_from_another_universe(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = Path(tmp)
            artifact = models_dir / "meta.json"
            artifact.write_text(
                json.dumps({"universe_symbols": ["OLD"], "params": {}, "feature_cols": []}),
                encoding="utf-8",
            )
            (models_dir / "meta_filter_latest.json").write_text(
                json.dumps({"artifact_path": str(artifact)}),
                encoding="utf-8",
            )
            model = MetaFilter(self.settings.ml, models_dir, universe_symbols=["NEW"])

            self.assertFalse(model.status()["loaded"])
            self.assertFalse(model.status()["meta"]["universe_compatible"])

    def test_clock_guardrail_weekday_and_weekend(self) -> None:
        wd = pd.Timestamp("2026-12-18 11:00:00", tz="Asia/Kolkata")
        self.assertTrue(clock.is_market_open(self.settings.session, wd))
        self.assertEqual(clock.session_phase(self.settings.session, wd), "INTRADAY")
        we = pd.Timestamp("2026-12-20 11:00:00", tz="Asia/Kolkata")
        self.assertFalse(clock.is_market_open(self.settings.session, we))
        self.assertEqual(clock.session_phase(self.settings.session, we), "WEEKEND")

    def test_bar_builder_1m_and_5m_rollup(self) -> None:
        bb = BarBuilder(["RELIANCE"], source="TEST")
        t0 = pd.Timestamp("2026-12-18 09:15:10", tz="Asia/Kolkata").to_pydatetime()
        for i in range(6):
            bb.on_tick("RELIANCE", 1250.0 + i, cum_volume=1000.0 + i * 250.0, ts=t0 + pd.Timedelta(minutes=i))
        df1 = bb.get_bars_df("RELIANCE", "1m")
        df5 = bb.get_bars_df("RELIANCE", "5m")
        self.assertEqual(len(df1), 6)
        self.assertGreaterEqual(len(df5), 2)

    def test_indicators_and_htf_gate(self) -> None:
        df = _synthetic_bars(30, 1000.0, 0.002)
        enr = enrich_bars(df, orb_bars=15)
        for col in ("vwap", "ema9", "ema21", "rsi", "atr", "rvol", "orb_high", "orb_low"):
            self.assertIn(col, enr.columns)
        cfg = self.settings.strategy.model_copy(deep=True)
        cfg.htf_stock_trend = True
        cfg.market_direction_gate = True
        cfg.breadth_long_min = 0.60
        _, cand_blocked = evaluate_symbol("TEST", "IT", df, cfg, prev_close=1000.0, breadth_ratio=0.40, stock_daily_trend=1)
        self.assertIsNone(cand_blocked)

    def test_risk_gate_and_charges(self) -> None:
        ch = estimate_charges(1250.0, 1270.0, 40, self.settings.costs, "BUY")
        self.assertGreater(ch, 0.0)
        ok = pre_trade_check(
            "RELIANCE", "ENERGY", "BUY", 1250.0, 1240.0, 1268.0,
            self.settings.capital, self.settings.costs,
            killed=False, daily_pnl=0.0, trades_today=0, open_positions={},
        )
        self.assertTrue(ok.allowed)
        self.assertGreater(ok.qty, 0)
        blocked_kill = pre_trade_check(
            "RELIANCE", "ENERGY", "BUY", 1250.0, 1240.0, 1268.0,
            self.settings.capital, self.settings.costs,
            killed=True, daily_pnl=0.0, trades_today=0, open_positions={},
        )
        self.assertFalse(blocked_kill.allowed)

    def test_pure_numpy_ml_models_and_metrics(self) -> None:
        rng = np.random.default_rng(7)
        X = rng.normal(size=(160, 4))
        y = ((X[:, 0] - 0.8 * X[:, 1]) > 0).astype(float)
        lr = fit_logreg(X, y)
        p_lr = predict_model(lr, X)
        self.assertGreater(roc_auc_np(y, p_lr), 0.9)
        self.assertLess(brier_np(y, p_lr), 0.15)
        gb = fit_gbstump(X, y, n_rounds=25, min_leaf=10)
        p_gb = predict_model(gb, X)
        self.assertGreater(roc_auc_np(y, p_gb), 0.85)

    def test_instance_lock_and_atomic_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lk = InstanceLock(Path(tmp) / "test.lock")
            ok1, _ = lk.acquire()
            self.assertTrue(ok1)
            sf = Path(tmp) / "state.json"
            save_state_atomic(sf, {"k": "v", "n": 42})
            loaded = load_state_file(sf)
            self.assertEqual(loaded, {"k": "v", "n": 42})
            lk.release()
            self.assertFalse(lk.path.exists())

    def test_engine_paper_lifecycle_and_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ts = self.settings.model_copy(deep=True)
            ts.storage.duckdb_path = str(Path(tmp) / "eng.duckdb")
            ts.storage.log_file = str(Path(tmp) / "eng.log")

            eng = CockpitEngine(ts, self.universe, auto_load_real=False)
            eng._seed_sim_history()
            eng.scan_once()
            ok, msg = eng.manual_order("RELIANCE", "BUY")
            self.assertTrue(ok, msg)
            self.assertIn("RELIANCE", eng.positions)
            eng.shutdown()
            for h in list(eng._log.handlers):
                h.close()
                eng._log.removeHandler(h)

            # Re-open engine on same DB/state and verify crash recovery!
            eng2 = CockpitEngine(ts, self.universe, auto_load_real=False)
            self.assertIn("RELIANCE", eng2.positions)
            ok_c, msg_c = eng2.close_position("RELIANCE", reason="TEST_CLOSE")
            self.assertTrue(ok_c, msg_c)
            self.assertEqual(len(eng2.store.recent_trades(limit=10)), 1)
            self.assertFalse(eng2.set_mode(exec_mode="LIVE", confirm_phrase="WRONG")[0])
            pf = eng2.preflight_report(check_ip=False)
            self.assertIn(pf["overall"], ("GO", "WARN", "NO-GO"))
            eng2.shutdown()
            for h in list(eng2._log.handlers):
                h.close()
                eng2._log.removeHandler(h)

    def test_ml_filter_shadow_vs_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mf = MetaFilter(self.settings.ml, Path(tmp))
            self.assertTrue(mf.should_allow(0.10)[0])  # shadow never vetoes
            mf._params = {"type": "logreg", "mean": [0.0], "std": [1.0], "weights": [0.0, 0.0]}
            ok, _ = mf.set_mode("gate", min_prob=0.55)
            self.assertTrue(ok)
            self.assertFalse(mf.should_allow(0.40)[0])
            self.assertTrue(mf.should_allow(0.70)[0])

    def test_duckstore_migrations_and_preflight(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            st = DuckStore(Path(tmp) / "m.duckdb")
            stats = st.stats()
            for k in ("bars_1m", "bars_5m_hist", "signals", "trades", "events"):
                self.assertIn(k, stats)
            pf = run_preflight_checks(self.settings, db_stats=stats, ml_loaded=False, edge_verdict="FAIL", lock_held=True)
            self.assertEqual(pf["overall"], "WARN")
            st.close()


if __name__ == "__main__":
    unittest.main()
