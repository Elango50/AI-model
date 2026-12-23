"""FastAPI server for the gated Nifty 100 intraday trading cockpit.

Starts with MOCK quotes; live order routes require a connected and armed Kotak session.
Broadcasts cockpit state over WebSocket `/ws/cockpit`.
"""
from __future__ import annotations

import asyncio
import csv
import io
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import charts, security
from core import clock
from core.screener_engine import CoPilotEngine
from execution import modes, portfolio_risk
from execution.swing_book import SwingBook
from ops import logging_setup
from ops.pipeline import build_steps, current_card_map, make_gate
from ops.store import Store
from research.universe import swing_universe
from ops.sync import SyncManager
from signals import swing_suggest

STATIC_DIR = Path(__file__).resolve().parent / "static"
engine = CoPilotEngine(feed_mode="MOCK")
charts.bind(engine)
logging_setup.setup()
store = Store()
book = SwingBook(store)
from execution import brokers as _brokers  # noqa: E402
from execution.upstox_broker import UpstoxBroker  # noqa: E402
upstox = UpstoxBroker()
_kotak = lambda: getattr(engine, "kotak", None)  # noqa: E731
_broker = _brokers.make_getter(store, _kotak, upstox)
# Intraday AUTO plumbing: the engine asks the mode store whether AUTO is on, and reports every automated action to the audit log.
engine.auto_mode_fn = lambda: modes.get_mode(store, "intraday") == "AUTO"
engine.auto_audit_fn = lambda action, detail, ok=True: store.audit(action, detail, ok=ok)
engine.auto_off_fn = lambda why: (store.put("mode:intraday", "MANUAL"), store.audit("auto.intraday.disengaged", why, ok=False))
sync_mgr = SyncManager(store, build_steps(
    store, book, _broker,
    {"intraday_backfill": lambda: engine.run_market_backfill(), "triple_barrier_train": lambda: engine.run_triple_barrier_train()},
))


@asynccontextmanager
async def lifespan(_app: FastAPI):
    engine.start()
    from ops import corp_watch
    import os
    watcher = None if os.getenv("PYTEST_CURRENT_TEST") else asyncio.create_task(corp_watch.loop(lambda: list(engine.symbols), lambda: [p["symbol"] for p in book.active()]))
    try:
        yield
    finally:
        if watcher:
            watcher.cancel()
        engine.shutdown()


app = FastAPI(title="Nifty 100 Intraday Trading Cockpit", version="3.0.0", lifespan=lifespan)


@app.exception_handler(clock.ClockUnverified)
async def _clock_unverified(_request, exc):
    # Market time is never taken from the local system clock; without a verified online reading actions are refused.
    return JSONResponse(status_code=503, content={"detail": f"market clock unverified: {exc}"})
API_TOKEN = security.install(app)
app.include_router(charts.router)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class PaperEnterReq(BaseModel):
    symbol: str
    side: str
    sl_price: float = 0.0
    target_price: float = 0.0


class HardSLReq(BaseModel):
    confirmed: bool


class PartialFillReq(BaseModel):
    unfld_sz: int = 0


class ScaleReq(BaseModel):
    extra_qty: int = 1


class ExitReq(BaseModel):
    exit_price: float | None = None
    reason: str = "MANUAL_EXIT"


class KotakLoginReq(BaseModel):
    totp: str | None = None


class LiveArmReq(BaseModel):
    confirm_phrase: str = ""


class TrailSLReq(BaseModel):
    trigger: float


class PremarketReq(BaseModel):
    headlines: dict[str, list[str]] | None = None


class CapitalReq(BaseModel):
    total_capital: float = Field(ge=1_000, le=100_000_000, allow_inf_nan=False)


@app.get("/")
async def root():
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8").replace("__API_TOKEN__", API_TOKEN)
    return HTMLResponse(html, headers={"Cache-Control": "no-store, no-cache, must-revalidate"})


@app.get("/favicon.ico")
async def favicon():
    return Response(status_code=204)


@app.get("/api/health")
async def health() -> dict[str, Any]:
    return {
        "ok": True,
        "read_only": not engine.live_orders_armed,
        "phase": engine.ledger.get_state()["phase"],
        "feed_mode": engine.feed_mode,
        "candle_source": engine.candle_source,
        "live_orders_armed": engine.live_orders_armed,
    }


@app.get("/api/cockpit")
async def get_cockpit() -> dict[str, Any]:
    return engine.snapshot()


@app.get("/api/capital")
async def get_capital() -> dict[str, float]:
    return engine.capital_profile()


@app.put("/api/capital")
async def set_capital(req: CapitalReq) -> dict[str, Any]:
    try:
        return {"ok": True, **engine.set_capital(req.total_capital)}
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/paper/enter")
async def paper_enter(req: PaperEnterReq) -> dict[str, Any]:
    ok, msg = engine.paper_enter(req.symbol, req.side, req.sl_price, req.target_price)
    if not ok:
        raise HTTPException(status_code=400, detail=msg)
    return {"ok": True, "message": msg}


@app.post("/api/position/hard_sl")
async def toggle_hard_sl(req: HardSLReq) -> dict[str, Any]:
    return engine.set_hard_sl_confirmed(req.confirmed)


@app.post("/api/position/partial_fill")
async def sim_partial(req: PartialFillReq) -> dict[str, Any]:
    return engine.simulate_partial_fill(req.unfld_sz)


@app.post("/api/position/scale")
async def sim_scale(req: ScaleReq) -> dict[str, Any]:
    return engine.simulate_scale_in(req.extra_qty)


@app.post("/api/position/exit")
async def exit_position(req: ExitReq) -> dict[str, Any]:
    ok, res = engine.exit_active_trade(req.exit_price, reason=req.reason)
    if not ok:
        raise HTTPException(status_code=409, detail=res.get("error", "Exit failed"))
    return {"ok": True, **res}


@app.post("/api/state/reset")
async def reset_state() -> dict[str, Any]:
    try:
        return {"ok": True, "state": engine.ledger.force_unlock_day(engine._now_dt(), "Manual reset")}
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get("/api/screener/debug/{symbol}")
async def screener_debug(symbol: str) -> dict[str, Any]:
    """Read-only: what the screener holds in memory for one symbol (bar count, first/last bars, metrics)."""
    sym = symbol.upper()
    c = engine.candles
    with c._lock:
        bars = list(c._bars.get(sym, []))
        pc = c._prev_close.get(sym)
    def _b(b): return {k: (str(v) if k == "ts" else v) for k, v in b.items() if k in ("ts", "open", "high", "low", "close", "volume", "vwap")}
    return {"symbol": sym, "candle_source": engine.candle_source, "seeded_session": engine._seeded_session_date, "bars": len(bars),
            "prev_close": pc, "first": _b(bars[0]) if bars else None, "last": _b(bars[-1]) if bars else None,
            "metrics": c.metrics(sym), "tick_count": c.tick_count}


@app.post("/api/screener/rescan")
async def screener_rescan() -> dict[str, Any]:
    return engine.force_rescan()


@app.post("/api/screener/pin/{symbol}")
async def screener_pin(symbol: str) -> dict[str, Any]:
    return engine.toggle_pin(symbol)


@app.post("/api/kotak/connect")
async def kotak_connect(req: KotakLoginReq) -> dict[str, Any]:
    try:
        res = await asyncio.to_thread(engine.connect_kotak, req.totp)
        return {"ok": True, **res}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/kotak/backfill")
async def kotak_backfill() -> dict[str, Any]:
    """Fill today's missing 5m history for symbols that were rate-limited at connect time (no re-login needed)."""
    return await asyncio.to_thread(engine.backfill_missing)


@app.post("/api/kotak/disconnect")
async def kotak_disconnect() -> dict[str, Any]:
    ok, msg = engine.disconnect_kotak()
    if not ok:
        raise HTTPException(status_code=409, detail=msg)
    return {"ok": True}


# ------------------------------------------------------------------ Strictly Gated LIVE Ordering
@app.post("/api/live/arm")
async def live_arm(req: LiveArmReq) -> dict[str, Any]:
    ok, msg = engine.arm_live(req.confirm_phrase)
    store.audit("live.arm", msg, ok=ok)
    if not ok:
        raise HTTPException(status_code=400, detail=msg)
    return {"ok": True, "message": msg, "live_orders_armed": engine.live_orders_armed}


@app.post("/api/live/disarm")
async def live_disarm() -> dict[str, Any]:
    ok, msg = engine.disarm_live()
    store.audit("live.disarm", msg, ok=ok)
    if not ok:
        raise HTTPException(status_code=409, detail=msg)
    return {"ok": True, "live_orders_armed": False}


@app.post("/api/order/live_enter")
async def live_enter(req: PaperEnterReq) -> dict[str, Any]:
    ok, msg = await asyncio.to_thread(engine.live_enter, req.symbol, req.side, req.sl_price, req.target_price)
    if not ok:
        raise HTTPException(status_code=400, detail=msg)
    return {"ok": True, "message": msg}


@app.post("/api/position/trail_sl")
async def trail_sl(req: TrailSLReq) -> dict[str, Any]:
    ok, msg = await asyncio.to_thread(engine.live_trail_sl, req.trigger)
    if not ok:
        raise HTTPException(status_code=400, detail=msg)
    return {"ok": True, "message": msg}


@app.post("/api/position/live_exit")
async def live_exit() -> dict[str, Any]:
    ok, res = await asyncio.to_thread(engine.live_exit)
    if not ok:
        raise HTTPException(status_code=400, detail=res.get("error", "Live exit failed"))
    return {"ok": True, **res}


# ------------------------------------------------------------------ Milestones 3 & 4 Engines
@app.post("/api/market/backfill")
async def market_backfill() -> dict[str, Any]:
    return await asyncio.to_thread(engine.run_market_backfill)


@app.post("/api/premarket/generate")
async def premarket_generate(req: PremarketReq) -> dict[str, Any]:
    return await asyncio.to_thread(engine.run_premarket_sheet, req.headlines)


class HistReq(BaseModel):
    days: int = 365


@app.post("/api/kotak/history_backfill")
async def kotak_history_backfill(req: HistReq) -> dict[str, Any]:
    res = await asyncio.to_thread(engine.start_history_backfill, max(30, min(1500, req.days)))
    if not res.get("ok"):
        raise HTTPException(status_code=409, detail=res.get("error", "failed"))
    return res


@app.get("/api/kotak/history_backfill")
async def kotak_history_status() -> dict[str, Any]:
    return getattr(engine, "hist_job", None) or {"running": False}


@app.post("/api/ml/ranker")
async def ml_ranker_train() -> dict[str, Any]:
    res = await asyncio.to_thread(engine.run_ranker_train)
    if not res.get("ok"):
        raise HTTPException(status_code=400, detail=res.get("error", "Ranker training failed"))
    return res


@app.get("/api/ml/triple_barrier")
async def ml_tb_status() -> dict[str, Any]:
    return engine.tb_ml.status()


@app.post("/api/ml/triple_barrier/train")
async def ml_tb_train() -> dict[str, Any]:
    res = await asyncio.to_thread(engine.run_triple_barrier_train)
    if not res.get("ok"):
        raise HTTPException(status_code=400, detail=res.get("error", "Triple-Barrier training failed"))
    return res


@app.post("/api/reflector/weekly")
async def reflector_weekly() -> dict[str, Any]:
    return await asyncio.to_thread(engine.run_weekly_reflection)


@app.get("/api/export/ledger.csv")
async def export_ledger_csv():
    rows = [r for r in engine.ledger.recent_ledger(limit=5000) if r.get("mode") != "PAPER"]   # simulated trades are not tax records
    cols = [
        "trade_id", "fy_label", "trade_date", "symbol", "side", "product", "mode", "qty",
        "planned_entry", "actual_entry", "actual_exit", "sl_price", "target_price",
        "held_minutes", "gross_pnl", "deductible_charges", "net_pre_tax_pnl",
        "est_tax_31_2", "net_post_tax_pnl", "abs_turnover", "pred_slippage", "actual_slippage", "exit_reason",
    ]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
    return PlainTextResponse(
        content=buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=itr3_speculative_ledger.csv"},
    )


# ------------------------------------------------------------------ Sync / Swing / Modes / Metrics
class SyncReq(BaseModel):
    retrain: bool = False
    full_refresh: bool = False
    skip_context: bool = False
    intraday: bool = False


class SwingEnterReq(BaseModel):
    symbol: str
    mode: str = "PAPER"


class SwingExitReq(BaseModel):
    id: int


class ModeReq(BaseModel):
    mode: str


def _promoted() -> bool:
    return swing_suggest._validation_status()["status"] == "PROMOTED"


def _health() -> str:
    return (store.get("model_health") or {}).get("status", "unknown")


def _pf() -> tuple[list[dict], list[float], float, dict[str, str]]:
    """(active positions, closed net P&L in time order, capital, sector map) for portfolio-limit checks."""
    closed = store.query("SELECT net_pnl FROM swing_positions WHERE status='CLOSED' AND net_pnl IS NOT NULL ORDER BY exit_date, id")
    sectors = {u.symbol: u.sector for u in swing_universe()}
    return book.active(), [r["net_pnl"] for r in closed], swing_suggest._capital(), sectors


def _month_pnl() -> float:
    m = clock.today_ist().strftime("%Y-%m")
    r = store.query("SELECT COALESCE(SUM(net_pnl),0) s FROM swing_positions WHERE status='CLOSED' AND exit_date LIKE ?", [m + "%"])
    return float(r[0]["s"])


@app.post("/api/sync/start")
async def sync_start(req: SyncReq) -> dict[str, Any]:
    store.audit("sync.start", json.dumps(req.model_dump()))
    ok, msg = sync_mgr.start(req.model_dump())
    if not ok:
        raise HTTPException(status_code=409, detail=msg)
    return {"ok": True, "message": msg}


@app.get("/api/sync/status")
async def sync_status() -> dict[str, Any]:
    return sync_mgr.status()


@app.get("/api/swing/suggestions")
async def swing_suggestions() -> dict[str, Any]:
    if not swing_suggest.OUT_JSON.exists():
        return {"available": False, "sync": sync_mgr.status()}
    data = json.loads(swing_suggest.OUT_JSON.read_text(encoding="utf-8"))
    blockers = modes.auto_blockers("swing", promoted=_promoted(), health=_health(), data_fresh=_health() != "STALE")
    act, cl, cap, sec = _pf()
    for c in data.get("suggestions", []):
        ok, why = portfolio_risk.check(c, act, cl, cap, sec, month_pnl=_month_pnl())
        c["portfolio_block"] = [] if ok else why
    data["portfolio"] = portfolio_risk.usage(act, cl, cap, sec, month_pnl=_month_pnl())
    return {"available": True, "mode": modes.get_mode(store, "swing"), "auto_blockers": blockers, "sync": sync_mgr.status(),
            "live_gate": make_gate(store, _broker)("LIVE")[1] or "open", **data}


@app.get("/api/swing/positions")
async def swing_positions() -> dict[str, Any]:
    from research.data import load_daily
    from research.universe import swing_symbols
    open_syms = [p["symbol"] for p in book.active()]
    d = load_daily(open_syms) if open_syms else {}
    return {"summary": book.summary(), "open": book.mark_to_market(d), "history": book.positions(("CLOSED", "CANCELLED"))[:30],
            "pending": book.positions(("PENDING",)), "reconcile": store.get("reconcile"), "live_frozen": store.get("live_frozen", False)}


@app.post("/api/swing/enter")
async def swing_enter(req: SwingEnterReq) -> dict[str, Any]:
    cards, asof = current_card_map()
    card = cards.get(req.symbol.upper())
    if card is None:
        raise HTTPException(status_code=404, detail=f"{req.symbol} is not a current actionable card")
    act, cl, cap, sec = _pf()
    from datetime import date as _d
    pok, why = portfolio_risk.check(card, act, cl, cap, sec, month_pnl=_month_pnl())
    why = why + (portfolio_risk.order_guard(card, asof or "", "PAPER", 0, _d.today().isoformat()) if req.mode.upper() == "PAPER" else [])
    if not pok or why:
        store.audit("swing.enter.blocked", f"{req.symbol} {req.mode}: {'; '.join(why)}", ok=False)
        raise HTTPException(status_code=400, detail="Portfolio limit: " + "; ".join(why))
    ok, msg, pid = await asyncio.to_thread(book.enter, card, asof, req.mode, make_gate(store, _broker), _broker())
    store.audit("swing.enter" if ok else "swing.enter.blocked", f"{req.symbol} {req.mode}: {msg}", ok=ok)
    if not ok:
        raise HTTPException(status_code=400, detail=msg)
    return {"ok": True, "message": msg, "id": pid}


@app.post("/api/swing/exit")
async def swing_exit(req: SwingExitReq) -> dict[str, Any]:
    rows = store.query("SELECT * FROM swing_positions WHERE id=?", [req.id])
    if not rows:
        raise HTTPException(status_code=404, detail="unknown position")
    from datetime import date
    from research.data import load_daily
    df = load_daily([rows[0]["symbol"]]).get(rows[0]["symbol"])
    last = float(df["close"].iloc[-1]) if df is not None else rows[0]["entry_px"] or rows[0]["entry_limit"]
    if rows[0]["mode"] == "PAPER":
        ok, msg = book.paper_exit(req.id, last, clock.today_ist().isoformat())
    else:
        b = _broker()
        if b is None or not getattr(b, "live_orders_armed", False):
            raise HTTPException(status_code=400, detail="broker not connected/armed")
        ok, msg = await asyncio.to_thread(book.live_exit, req.id, b, last)
    store.audit("swing.exit" if ok else "swing.exit.failed", f"id={req.id} {rows[0]['symbol']} {rows[0]['mode']}: {msg}", ok=ok)
    if not ok:
        raise HTTPException(status_code=400, detail=msg)
    return {"ok": True, "message": msg}


@app.get("/api/mode")
async def get_modes() -> dict[str, Any]:
    return {t: {"mode": modes.get_mode(store, t),
                "auto_blockers": modes.auto_blockers(t, promoted=_promoted(), health=_health(), data_fresh=_health() != "STALE", live_feed=engine.feed_mode == "KOTAK")} for t in modes.TABS}


@app.post("/api/mode/{tab}")
async def set_mode(tab: str, req: ModeReq) -> dict[str, Any]:
    ok, msg = modes.set_mode(store, tab, req.mode, promoted=_promoted(), health=_health(), data_fresh=_health() != "STALE", live_feed=engine.feed_mode == "KOTAK")
    store.audit("mode.set", f"{tab} -> {req.mode}: {msg}", ok=ok)
    if not ok:
        raise HTTPException(status_code=409, detail=msg)
    return {"ok": True, "message": msg}


@app.post("/api/flatten_all")
async def flatten_all() -> dict[str, Any]:
    """Panic button: both tabs to MANUAL, cancel all PENDING paper/live entries. Open positions are NOT auto-sold (use Exit)."""
    store.audit("flatten_all", "panic: modes -> MANUAL, pending cancelled")
    upstox.disarm_live_orders()
    for t in modes.TABS:
        store.put(f"mode:{t}", "MANUAL")
    pend = book.positions(("PENDING",))
    b = _broker()
    for p in pend:
        if p["mode"] == "LIVE" and b is not None and p.get("broker_entry_id"):
            try:
                b.cancel_order(p["broker_entry_id"])
            except Exception:
                pass
        store.execute("UPDATE swing_positions SET status='CANCELLED', exit_reason='PANIC', note='flatten_all' WHERE id=?", [p["id"]])
    return {"ok": True, "modes": "MANUAL", "pending_cancelled": len(pend), "open_positions_remaining": len(book.positions(("OPEN", "EXIT_DUE", "EXITING")))}


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


class BrokerSelectReq(BaseModel):
    name: str


class UpstoxArmReq(BaseModel):
    confirm_phrase: str


@app.get("/api/broker")
async def broker_status() -> dict[str, Any]:
    k = _kotak()
    return {"swing_broker": _brokers.get_choice(store),
            "kotak": {"connected": bool(getattr(k, "connected", False)), "armed": bool(getattr(k, "live_orders_armed", False))},
            "upstox": upstox.diag()}


@app.post("/api/broker/select")
async def broker_select(req: BrokerSelectReq) -> dict[str, Any]:
    ok, msg = _brokers.set_choice(store, req.name)
    store.audit("broker.select", f"{req.name}: {msg}", ok=ok)
    if not ok:
        raise HTTPException(status_code=409, detail=msg)
    return {"ok": True, "message": msg}


@app.get("/api/upstox/login_url")
async def upstox_login_url() -> dict[str, Any]:
    try:
        return {"url": upstox.login_url()}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/upstox/callback")
async def upstox_callback(code: str = "", state: str = "") -> dict[str, Any]:
    """Upstox redirects here after you log in at Upstox. The state nonce must match the one issued by login_url."""
    try:
        await asyncio.to_thread(upstox.complete_login, code, state)
    except Exception as e:
        store.audit("upstox.login", str(e), ok=False)
        raise HTTPException(status_code=400, detail=str(e))
    store.audit("upstox.login", "connected")
    return {"ok": True, "message": "Upstox connected. Return to the cockpit tab. Live orders are still DISARMED."}


@app.post("/api/upstox/arm")
async def upstox_arm(req: UpstoxArmReq) -> dict[str, Any]:
    ok, msg = upstox.arm_live_orders(req.confirm_phrase)
    store.audit("upstox.arm", msg, ok=ok)
    if not ok:
        raise HTTPException(status_code=400, detail=msg)
    return {"ok": True, "message": msg}


@app.post("/api/upstox/disarm")
async def upstox_disarm() -> dict[str, Any]:
    upstox.disarm_live_orders()
    store.audit("upstox.disarm", "disarmed")
    return {"ok": True}


def _evidence() -> dict[str, Any]:
    from ops import scoreboard as sb
    from research.data import load_daily
    from research.universe import swing_symbols
    sc = sb.compute(store, load_daily(swing_symbols()))
    return {"promoted": swing_suggest._validation_status()["status"] == "PROMOTED", "scoreboard_status": sc.get("status", "unknown"), "scoreboard": sc}


@app.get("/api/analyst/{symbol}")
async def analyst_explain(symbol: str, llm: bool = True) -> dict[str, Any]:
    """Advisory explanation of one swing card: code-decided verdict, cited facts, base rates, optional local-LLM wording (validated)."""
    from analyst import agent
    from core.config import load_settings
    if not swing_suggest.OUT_JSON.exists():
        raise HTTPException(status_code=404, detail="no suggestions yet: run Sync")
    data = json.loads(swing_suggest.OUT_JSON.read_text(encoding="utf-8"))
    card = next((c for c in list(data.get("suggestions", [])) + list(data.get("avoid", [])) if c["symbol"].upper() == symbol.upper()), None)
    if card is None:
        raise HTTPException(status_code=404, detail=f"{symbol} is not in the current suggestions")
    ev = await asyncio.to_thread(_evidence)
    out = await asyncio.to_thread(agent.explain, card, data.get("regime"), ev, load_settings().ollama, llm)
    store.audit("analyst.explain", f"{card['symbol']} -> {out['verdict']} (llm={out['llm_used']})")
    return out


@app.get("/api/baseline")
async def baseline() -> dict[str, Any]:
    from signals import baseline as bl
    return await asyncio.to_thread(bl.plan)


@app.get("/api/scoreboard")
async def scoreboard() -> dict[str, Any]:
    """Forward evidence: resolved suggestions vs equal-weight and random baselines (frozen success bar)."""
    from ops import scoreboard as sb
    from research.data import load_daily
    from research.universe import swing_symbols
    return sb.compute(store, load_daily(swing_symbols()))


@app.get("/api/performance")
async def performance() -> dict[str, Any]:
    """Closed swing-book analytics: equity curve, drawdown, expectancy, by-exit-reason."""
    rows = store.query("SELECT symbol,mode,entry_px,exit_px,qty,stop,net_pnl,exit_reason,entry_date,exit_date FROM swing_positions "
                       "WHERE status='CLOSED' AND net_pnl IS NOT NULL ORDER BY exit_date, id")
    cap = swing_suggest._capital()
    pnl = [r["net_pnl"] for r in rows]
    cum, curve, peak, mdd = 0.0, [], 0.0, 0.0
    for r in rows:
        cum += r["net_pnl"]
        peak = max(peak, cum)
        mdd = min(mdd, cum - peak)
        curve.append({"date": r["exit_date"], "equity": round(cum, 2)})
    wins = [x for x in pnl if x > 0]
    losses = [x for x in pnl if x <= 0]
    rmult = []
    for r in rows:
        risk = (r["entry_px"] - r["stop"]) * r["qty"] if r["entry_px"] and r["stop"] else 0
        if risk > 0:
            rmult.append(r["net_pnl"] / risk)
    by = {}
    for r in rows:
        k = r["exit_reason"] or "?"
        b = by.setdefault(k, {"n": 0, "pnl": 0.0})
        b["n"] += 1
        b["pnl"] = round(b["pnl"] + r["net_pnl"], 2)
    return {"n": len(rows), "net_pnl": round(sum(pnl), 2), "return_pct": round(sum(pnl) / cap * 100, 2) if cap else None,
            "win_rate_pct": round(100 * len(wins) / len(pnl), 1) if pnl else None,
            "profit_factor": round(sum(wins) / abs(sum(losses)), 2) if losses and sum(losses) else None,
            "avg_win": round(sum(wins) / len(wins), 2) if wins else None, "avg_loss": round(sum(losses) / len(losses), 2) if losses else None,
            "expectancy_r": round(sum(rmult) / len(rmult), 3) if rmult else None, "max_drawdown": round(mdd, 2),
            "tax": __import__("research.tax", fromlist=["estimate"]).estimate(store.query("SELECT net_pnl,entry_px,exit_px,qty,exit_date FROM swing_positions WHERE status='CLOSED'")),
            "by_exit": by, "curve": curve[-300:], "min_trades_for_confidence": 30}


@app.get("/api/research/summary")
async def research_summary() -> dict[str, Any]:
    reg = _read_json(Path("models/strategy_registry.json"))
    fb = _read_json(Path("models/false_breakout_report.json"))
    xs = _read_json(Path("models/xsec_rank_report.json"))
    tb = _read_json(Path("models/tb_ml_report.json"))
    strategies = [{"name": k, "verdict": v.get("verdict"), "fails": v.get("fails", [])[:3],
                   **{m: (v.get("metrics") or {}).get(m) for m in ("oos_trades", "exp_r", "pf", "dsr", "pbo", "win_rate", "cagr", "max_dd")}} for k, v in (reg.get("strategies") or {}).items()]
    from ops.model_registry import current_champion
    ch = current_champion()
    return {"swing_validation": swing_suggest._validation_status(), "gate": reg.get("gate"), "cost_pct": reg.get("round_trip_cost_pct"),
            "n_trials": reg.get("n_trials"), "benchmark": reg.get("benchmark_buy_hold"), "caveats": reg.get("caveats", []),
            "data_range": reg.get("data_range"), "strategies": strategies,
            "false_breakout": {k: fb.get(k) for k in ("events", "base_false_rate_pct", "mean_oos_auc", "accepted_false_rate_pct", "rejected_false_rate_pct", "live_cutoff", "generated_at")},
            "fb_folds": fb.get("folds", []), "fb_variants": fb.get("variants", []),
            "champion": None if not ch else {"version": ch["version"], "auc": ch["report"].get("mean_oos_auc")},
            "xsec": {k: xs.get(k) for k in ("mean_rank_IC", "top_vs_universe_excess_per_period_pct", "excess_tstat", "topK_ungated", "top_features")},
            "intraday_ml": {"oos_auc": tb.get("oos_auc"), "holdout_auc": tb.get("promotion_holdout_auc"), "sessions": tb.get("sessions"),
                            "trained": tb.get("trained_at_ist"), "verdict": "NO EDGE (AUC ~0.5, 60 sessions)" if (tb.get("oos_auc") or 0) < 0.55 else "check holdout"},
            "model_health": store.get("model_health"), "data_quality": store.get("data_quality"),
            "experiments": {"feature_lab": _read_json(Path("models/feature_lab_report.json")), "portfolio_lab": _read_json(Path("models/portfolio_lab_report.json")),
                            "gap_model": _read_json(Path("models/gap_model_report.json"))}}


@app.get("/api/ops/status")
async def ops_status() -> dict[str, Any]:
    runs = store.query("SELECT id,started,finished,ok,options,steps FROM sync_runs ORDER BY id DESC LIMIT 12")
    for r in runs:
        r["steps"] = json.loads(r["steps"] or "[]")
        r["options"] = json.loads(r["options"] or "{}")
    bdir = store.path.parent / "backups"
    backups = sorted(p.name for p in bdir.glob("ops_*.sqlite"))[-5:] if bdir.exists() else []
    import os
    return {"live_orders_armed": engine.live_orders_armed, "live_frozen": bool(store.get("live_frozen", False)),
            "reconcile": store.get("reconcile"), "modes": {t: modes.get_mode(store, t) for t in modes.TABS},
            "feed_mode": getattr(engine, "feed_mode", "MOCK"), "telegram_alerts": bool(os.environ.get("TELEGRAM_BOT_TOKEN") and os.environ.get("TELEGRAM_CHAT_ID")),
            "limits": portfolio_risk.limits(), "profile": portfolio_risk.profile(), "records": store.verify_advice(), "sync_runs": runs, "backups": backups, "data_quality": store.get("data_quality"),
            "model_health": store.get("model_health"), "capital": swing_suggest._capital()}


@app.get("/api/records")
async def advice_records(limit: int = 200, fmt: str = "json"):
    """Hash-chained record of every idea shown (what, when, why). `fmt=csv` for export."""
    rows = store.query("SELECT id,ts,asof,symbol,decision,payload,hash FROM advice_record ORDER BY id DESC LIMIT ?", [max(1, min(limit, 5000))])
    if fmt == "csv":
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["id", "ts", "asof", "symbol", "decision", "payload_json", "hash"])
        for r in rows:
            w.writerow([r["id"], r["ts"], r["asof"], r["symbol"], r["decision"], r["payload"], r["hash"]])
        return Response(content=buf.getvalue(), media_type="text/csv", headers={"Content-Disposition": "attachment; filename=advice_records.csv"})
    return {"verify": store.verify_advice(), "rows": [{k: v for k, v in r.items() if k != "payload"} for r in rows]}


@app.get("/api/audit")
async def audit_log(limit: int = 100) -> dict[str, Any]:
    return {"rows": store.query("SELECT ts,action,detail,ok FROM audit_log ORDER BY id DESC LIMIT ?", [max(1, min(limit, 500))])}


@app.get("/api/metrics")
async def metrics() -> PlainTextResponse:
    h = store.get("model_health") or {}
    sm = sync_mgr.status()
    lines = [
        f"cockpit_live_orders_armed {int(engine.live_orders_armed)}",
        f"cockpit_swing_active_positions {book.summary()['active']}",
        f"cockpit_swing_closed_net_pnl {book.summary()['net_pnl']}",
        f"cockpit_model_health_ok {int(h.get('status') == 'OK')}",
        f"cockpit_live_frozen {int(bool(store.get('live_frozen', False)))}",
        f"cockpit_sync_running {int(bool(sm.get('running')))}",
        f"cockpit_sync_last_ok {int(bool(sm.get('ok')))}",
    ]
    return PlainTextResponse("\n".join(lines) + "\n")


@app.websocket("/ws/cockpit")
async def ws_cockpit(ws: WebSocket) -> None:
    if not security.ws_authorized(ws, API_TOKEN):
        await ws.close(code=1008)
        return
    await ws.accept()
    try:
        while True:
            await ws.send_json(engine.snapshot())
            await asyncio.sleep(0.8)
    except WebSocketDisconnect:
        return
    except Exception:
        return
