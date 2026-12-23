"""Full production pytest suite: Milestones 1–4 + strictly gated live order interlocks."""
from __future__ import annotations

import os
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from engines.decision_policy import decide_entry, decide_exit

from core.cost_tax_gate import CostTaxGate, load_trading_config
from core.screener_engine import CoPilotEngine
from core.state_ledger import StateLedger, indian_fy_label
from engines.chronos_forecaster import forecast_p10_p50_p90
from engines.ollama_reflector import OllamaReflector
from engines.premarket_bias import score_headline_sentiment
from engines.stumpy_matcher import find_top_twins
from feeds.broker_bridge import KotakNeoV3Bridge


def test_long_and_short_exact_charge_symmetry() -> None:
    gate = CostTaxGate(load_trading_config())
    long_rt = gate.compute_round_trip("BUY", 1000.0, 1000.0, 100, include_slippage=False)
    short_rt = gate.compute_round_trip("SELL", 1000.0, 1000.0, 100, include_slippage=False)

    assert long_rt.entry_leg.brokerage == pytest.approx(10.0)
    assert long_rt.exit_leg.brokerage == pytest.approx(10.0)
    assert long_rt.entry_leg.stt == pytest.approx(0.0)
    assert long_rt.exit_leg.stt == pytest.approx(25.0)
    assert short_rt.entry_leg.stt == pytest.approx(25.0)
    assert short_rt.exit_leg.stt == pytest.approx(0.0)
    assert long_rt.entry_leg.stamp_duty == pytest.approx(3.0)
    assert short_rt.exit_leg.stamp_duty == pytest.approx(3.0)
    assert long_rt.deductible_charges == pytest.approx(short_rt.deductible_charges)

    expected_txn = 200000.0 * 0.0000307
    expected_sebi = 200000.0 * 0.000001
    expected_gst = (20.0 + expected_txn + expected_sebi) * 0.18
    expected_total = 20.0 + 25.0 + 3.0 + expected_txn + expected_sebi + expected_gst
    assert long_rt.deductible_charges == pytest.approx(expected_total, abs=0.02)


def test_hard_1000_risk_cap_and_2x_mis_notional() -> None:
    gate = CostTaxGate(load_trading_config())
    res = gate.evaluate_trade("RELIANCE", "BUY", entry_price=1000.0, sl_price=995.0, target_price=1016.0, atr=6.0)
    assert res.notional <= 200000.0
    assert res.net_loss_at_sl <= 1000.0
    assert res.max_chase_price == pytest.approx(1001.20)
    assert res.approved is True
    assert res.net_pre_tax_rr >= 2.2
    assert res.friction_to_gross_pct <= 12.0


def test_veto_below_2_2_rr_and_high_friction() -> None:
    gate = CostTaxGate(load_trading_config())
    low_rr = gate.evaluate_trade("TCS", "BUY", entry_price=2500.0, sl_price=2480.0, target_price=2530.0, atr=18.0)
    assert low_rr.approved is False
    high_fric = gate.evaluate_trade("INFY", "SELL", entry_price=1500.0, sl_price=1501.0, target_price=1497.0, atr=2.0)
    assert high_fric.approved is False


def test_model_decision_policy_entry_and_monotonic_exit() -> None:
    promoted = {
        "tb_prob": 0.68,
        "tb_er": 0.18,
        "tb_confidence": "HIGH",
        "tb_gate_status": "PASS",
        "ranker_prob": 0.61,
        "ml_prob": 0.58,
    }
    entry = decide_entry(promoted)
    assert entry.action == "ENTER"

    weak = dict(promoted, tb_prob=0.35, tb_er=-0.30, tb_confidence="VETO")
    assert decide_entry(weak).action == "NO_ENTRY"

    be = decide_exit(
        side="BUY",
        entry=1000.0,
        ltp=1010.0,
        sl=990.0,
        tp=1026.0,
        r_multiple=1.0,
        held_minutes=20,
        cost_breakeven=1001.5,
    )
    assert be.action == "TIGHTEN_BREAKEVEN"
    assert be.proposed_sl == 1001.5

    widening = decide_exit(
        side="BUY",
        entry=1000.0,
        ltp=1005.0,
        sl=995.0,
        tp=1026.0,
        r_multiple=0.5,
        held_minutes=10,
        cost_breakeven=990.0,
    )
    assert widening.action == "HOLD"
    assert widening.proposed_sl == 995.0


def test_user_capital_recalculates_and_persists_notional() -> None:
    cfg = load_trading_config()
    with tempfile.TemporaryDirectory() as tmp:
        capital_file = Path(tmp) / "capital.json"
        sqlite_file = Path(tmp) / "state.sqlite"
        eng = CoPilotEngine(
            cfg=cfg,
            sqlite_path=sqlite_file,
            capital_settings_path=capital_file,
            feed_mode="MOCK",
        )
        profile = eng.set_capital(250000.0)
        assert profile["capital"] == pytest.approx(250000.0)
        assert profile["max_notional"] == pytest.approx(500000.0)
        assert profile["max_risk_per_trade"] == pytest.approx(1000.0)
        eng.shutdown()

        restored = CoPilotEngine(
            cfg=load_trading_config(),
            sqlite_path=Path(tmp) / "restored.sqlite",
            capital_settings_path=capital_file,
            feed_mode="MOCK",
        )
        assert restored.capital_profile()["capital"] == pytest.approx(250000.0)
        assert restored.gate.max_notional == pytest.approx(500000.0)
        ok, _ = restored.ledger.enter_trade(
            {
                "symbol": "RELIANCE",
                "side": "BUY",
                "qty": 1,
                "entry_price": 1000.0,
                "sl_price": 990.0,
                "target_price": 1025.0,
            },
            restored._now_dt(),
        )
        assert ok is True
        with pytest.raises(ValueError, match="position is open"):
            restored.set_capital(300000.0)
        restored.shutdown()


def test_sqlite_state_recovery_partial_fill_cooldown_and_daily_lock() -> None:
    cfg = load_trading_config()
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "state.sqlite"
        t0 = datetime(2026, 12, 18, 10, 0, 0)
        led = StateLedger(db, cfg)

        ok, _ = led.enter_trade(
            {"symbol": "RELIANCE", "side": "BUY", "qty": 20, "entry_price": 1250.0, "sl_price": 1230.0, "target_price": 1310.0, "unfld_sz": 10},
            t0,
        )
        assert ok is True
        led.close()

        led2 = StateLedger(db, cfg)
        st = led2.get_state(t0 + timedelta(seconds=70))
        assert st["phase"] == "IN_TRADE"
        assert st["active_position"]["unfld_sz"] == 10

        res1 = led2.close_active_trade(1265.0, t0 + timedelta(minutes=5), "TARGET")
        assert res1["state"]["phase"] == "COOLDOWN"
        assert res1["trade"]["est_tax_31_2"] > 0
        assert res1["trade"]["abs_turnover"] == pytest.approx(
            abs(res1["trade"]["actual_entry"] * res1["trade"]["qty"])
            + abs(res1["trade"]["actual_exit"] * res1["trade"]["qty"])
        )

        ok_cd, _ = led2.enter_trade({"symbol": "TCS", "side": "BUY", "qty": 10, "entry_price": 2500.0}, t0 + timedelta(minutes=6))
        assert ok_cd is False

        assert led2.get_state(t0 + timedelta(minutes=18))["phase"] == "SCREENER"

        led2.enter_trade({"symbol": "SBIN", "side": "BUY", "qty": 100, "entry_price": 800.0, "sl_price": 790.0, "target_price": 830.0}, t0 + timedelta(minutes=20))
        res2 = led2.close_active_trade(782.0, t0 + timedelta(minutes=30), "SL")
        assert res2["state"]["phase"] == "LOCKED_FOR_DAY"
        fs = led2.fy_summary(indian_fy_label(t0))
        assert fs["trades"] == 0 and fs["paper_trades"] == 2          # simulated trades never enter tax figures
        led2.close()


def test_reset_refuses_active_position_and_uncertain_entry_requires_matching_order_id() -> None:
    cfg = load_trading_config()
    with tempfile.TemporaryDirectory() as tmp:
        led = StateLedger(Path(tmp) / "state.sqlite", cfg)
        now = datetime(2026, 12, 18, 10, 0)
        ok, _ = led.enter_trade(
            {
                "symbol": "RELIANCE",
                "side": "BUY",
                "qty": 2,
                "entry_price": 1250.0,
                "mode": "LIVE",
                "entry_order_id": "entry-1",
                "execution_uncertain": True,
            },
            now,
        )
        assert ok is True
        with pytest.raises(ValueError, match="position is active"):
            led.force_unlock_day(now)
        assert led.clear_confirmed_unfilled_entry("other-order", now) is False
        assert led.clear_confirmed_unfilled_entry("entry-1", now) is True
        assert led.get_state(now)["phase"] == "SCREENER"
        led.close()


def test_live_order_bridge_safety_interlocks() -> None:
    bridge = KotakNeoV3Bridge(segment="nse_cm")
    assert bridge.live_orders_armed is False
    with pytest.raises(RuntimeError, match="not connected"):
        bridge.place_limit_order("RELIANCE", "BUY", 10, 1250.0)
    with pytest.raises(RuntimeError, match="not connected"):
        bridge.place_sl_order("RELIANCE", "SELL", 10, 1235.0, 1232.0)

    # Simulate connected state without arming phrase -> MUST STILL BLOCK
    bridge.connected = True
    bridge.client = object()
    assert bridge.arm_live_orders("WRONG_PHRASE")[0] is False
    with pytest.raises(RuntimeError, match="DISARMED"):
        bridge.place_limit_order("RELIANCE", "BUY", 10, 1250.0)
    ok_arm, _ = bridge.arm_live_orders("ENABLE_LIVE_ORDERS")
    assert ok_arm is True
    bridge.disarm_live_orders()
    assert bridge.live_orders_armed is False


def test_limit_order_reports_partial_fill_and_unconfirmed_cancel() -> None:
    class FakeClient:
        def place_order(self, **kwargs: object) -> dict[str, str]:
            assert kwargs["quantity"] == "10"
            return {"nOrdNo": "order-1"}

        def cancel_order(self, **kwargs: object) -> dict[str, str]:
            assert kwargs["order_id"] == "order-1"
            return {}

    bridge = KotakNeoV3Bridge(segment="nse_cm")
    bridge.connected = True
    bridge.live_orders_armed = True
    bridge.client = FakeClient()
    def cancelled_status(order_id: str) -> dict[str, object]:
        assert order_id == "order-1"
        return {
            "status": "cancelled",
            "price": 1250.0,
            "filled_quantity": 3,
            "unfilled_quantity": 7,
        }

    bridge.order_status = cancelled_status
    partial = bridge.place_limit_order("RELIANCE", "BUY", 10, 1250.0, wait_fill_sec=0)
    assert partial["status"] == "partial"
    assert partial["filled_quantity"] == 3
    assert partial["unfilled_quantity"] == 7

    def open_status(order_id: str) -> dict[str, object]:
        assert order_id == "order-1"
        return {
            "status": "open",
            "price": 1250.0,
            "filled_quantity": 2,
            "unfilled_quantity": 8,
        }

    bridge.order_status = open_status
    uncertain = bridge.place_limit_order("RELIANCE", "BUY", 10, 1250.0, wait_fill_sec=0)
    assert uncertain["status"] == "uncertain"
    assert uncertain["filled_quantity"] == 2


def test_ranker_rejects_artifact_with_different_feature_contract() -> None:
    import json
    from engines.lgbm_ranker import FrictionRanker

    with tempfile.TemporaryDirectory() as tmp:
        metadata = Path(tmp) / "ranker.json"
        metadata.write_text(json.dumps({"feature_cols": ["legacy"], "params": {}}), encoding="utf-8")
        ranker = FrictionRanker(meta_path=metadata)
        assert ranker.status()["loaded"] is False
        assert "feature contract" in ranker.status()["error"]


def test_milestone3_and_4_engines_cpu() -> None:
    # Sentiment
    s_pos = score_headline_sentiment("Reliance reports strong profit beat and record growth")
    assert s_pos["label"] == "BULL"
    # STUMPY twin matcher
    rng = np.random.default_rng(42)
    hist = np.cumsum(rng.normal(0.05, 0.8, size=400)) + 1000.0
    twins = find_top_twins(hist[-10:], hist[:-12], horizon=6, top_k=10, side="BUY")
    assert twins["twins_found"] == 10
    # Probabilistic P10/P50/P90 bands
    bands = forecast_p10_p50_p90(1250.0, 8.0, "BUY", horizon_bars=6, twin_returns_pct=twins["fwd_returns"])
    assert bands["p10_price"] <= bands["p50_price"] <= bands["p90_price"]
    # Weekly post-mortem reflector (offline SQLite quant fallback)
    cfg = load_trading_config()
    with tempfile.TemporaryDirectory() as tmp:
        led = StateLedger(Path(tmp) / "ref.sqlite", cfg)
        ref = OllamaReflector()
        out = ref.run_weekly_postmortem(led, datetime(2026, 12, 20, 12, 0))
        assert out["ok"] is True
        assert len(led.recent_lessons()) == 1
        led.close()


def test_engine_phase1_to_phase2_to_cooldown_and_live_disarmed() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        eng = CoPilotEngine(sqlite_path=Path(tmp) / "eng.sqlite", feed_mode="MOCK")
        snap1 = eng.snapshot()
        assert snap1["live_orders_armed"] is False
        assert snap1["phase"] == "SCREENER"
        assert len(snap1["trade_cards"]) >= 1, "Expected approved Mock Trade Cards"

        # Unarmed live_enter MUST fail
        ok_l, msg_l = eng.live_enter(snap1["trade_cards"][0]["symbol"], snap1["trade_cards"][0]["side"], 0, 0)
        assert ok_l is False and "DISARMED" in msg_l

        card = snap1["trade_cards"][0]
        ok, _ = eng.paper_enter(card["symbol"], card["side"], card["sl_price"], card["target_price"])
        assert ok is True
        snap2 = eng.snapshot()
        assert snap2["phase"] == "IN_TRADE"
        assert snap2["trade_cards"] == []
        assert snap2["screener_frozen"] is True
        assert not any(w["code"] == "NO_SL" for w in snap2["active_position"]["warnings"])   # paper trades have no broker stop

        eng.set_hard_sl_confirmed(True)
        assert not any(w["code"] == "NO_SL" for w in eng.snapshot()["active_position"]["warnings"])

        ok_ex, res = eng.exit_active_trade()
        assert ok_ex is True
        assert res["state"]["phase"] in ("COOLDOWN", "LOCKED_FOR_DAY")
        eng.shutdown()


def test_senior_trader_audit_fixes() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        eng = CoPilotEngine(sqlite_path=Path(tmp) / "audit.sqlite", feed_mode="MOCK")
        snap1 = eng.snapshot()
        card = snap1["trade_cards"][0]
        sym = card["symbol"]

        # 1) RSI14 present in live passive metrics (aligned with LightGBM training)
        m = eng.candles.metrics(sym)
        assert "rsi14" in m and 0.0 <= m["rsi14"] <= 100.0

        # 2) Pin / unpin works cleanly
        pr = eng.toggle_pin(sym)
        assert pr["pinned"] is True
        assert eng.toggle_pin(sym)["pinned"] is False

        # 3) Enter trade & verify monotonic trailing SL (cannot widen risk!)
        ok, _ = eng.paper_enter(sym, card["side"], card["sl_price"], card["target_price"])
        assert ok is True
        bad_sl = card["sl_price"] - 5.0 if card["side"] == "BUY" else card["sl_price"] + 5.0
        ok_widen, msg_widen = eng.live_trail_sl(bad_sl)
        assert ok_widen is False and "cannot widen" in msg_widen.lower()

        # 4) Trailing SL to entry keeps R-multiple anchored to initial_risk_inr (no R explosion!)
        pos_before = eng.snapshot()["active_position"]
        r_before = pos_before["r_multiple"]
        good_sl = pos_before["entry_price"] - 0.05 if card["side"] == "BUY" else pos_before["entry_price"] + 0.05
        ok_tight, _ = eng.live_trail_sl(good_sl)
        assert ok_tight is True
        pos_after = eng.snapshot()["active_position"]
        assert abs(pos_after["r_multiple"] - r_before) < 0.25
        # Risk breach warning must NOT fire when trailed tight near breakeven
        assert not any(w["code"] == "RISK_BREACH" for w in pos_after["warnings"])

        eng.shutdown()


def test_triple_barrier_dual_head_ml() -> None:
    import json
    import engines.triple_barrier_ml as tb_module
    from engines.triple_barrier_ml import TB_FEATURES, TripleBarrierPredictor

    with tempfile.TemporaryDirectory() as tmp:
        report_path = Path(tmp) / "legacy_report.json"
        report_path.write_text(
            json.dumps({"universe_symbols": ["RELIANCE"], "feature_cols": ["legacy"]}),
            encoding="utf-8",
        )
        pred = TripleBarrierPredictor(report_path=report_path)
        if not tb_module._HAS_LGBM:
            pytest.skip("LightGBM is not installed")
        st = pred.status()
        assert st["loaded"] is False
        assert "feature contract" in st["error"]
    feats = {k: 0.0 for k in TB_FEATURES}
    feats["rvol"] = 1.6
    feats["breadth_aligned"] = 0.72
    out_buy = pred.predict_trade(feats, side="BUY", entry=1000.0, sl_dist=8.0, twin_win_rate_pct=60.0)
    assert out_buy["tb_loaded"] is False
    assert out_buy["tb_gate_status"] == "UNAVAILABLE"
    pred._m_entry = object()
    pred._report = {"promotion_status": "PASS"}
    feats["setup_code"] = 3.0
    unsupported = pred.predict_trade(feats, side="BUY", entry=1000.0, sl_dist=8.0)
    assert unsupported["tb_confidence"] == "VETO"
    assert unsupported["tb_gate_status"] == "UNSUPPORTED_SETUP"

    with tempfile.TemporaryDirectory() as tmp:
        eng = CoPilotEngine(sqlite_path=Path(tmp) / "tb.sqlite", feed_mode="MOCK")
        try:
            snap = eng.snapshot()
            tb_status = snap["ai_status"]["tb_ml"]
            if not tb_status["universe_compatible"]:
                assert tb_status["loaded"] is False
            if snap["trade_cards"]:
                c0 = snap["trade_cards"][0]
                assert "tb_confidence" in c0 and "tb_tp_price" in c0 and "tb_sl_price" in c0
        finally:
            eng.shutdown()
