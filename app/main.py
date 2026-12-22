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
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import security
from core.screener_engine import CoPilotEngine
from execution import modes
from execution.swing_book import SwingBook
from ops import logging_setup
from ops.pipeline import build_steps, current_card_map, make_gate
from ops.store import Store
from ops.sync import SyncManager
from signals import swing_suggest

STATIC_DIR = Path(__file__).resolve().parent / "static"
engine = CoPilotEngine(feed_mode="MOCK")
logging_setup.setup()
store = Store()
book = SwingBook(store)
_broker = lambda: getattr(engine, "kotak", None)  # noqa: E731
sync_mgr = SyncManager(store, build_steps(
    store, book, _broker,
    {"intraday_backfill": lambda: engine.run_market_backfill(), "triple_barrier_train": lambda: engine.run_triple_barrier_train()},
))


@asynccontextmanager
async def lifespan(_app: FastAPI):
    engine.start()
    try:
        yield
    finally:
        engine.shutdown()


app = FastAPI(title="Nifty 100 Intraday Trading Cockpit", version="3.0.0", lifespan=lifespan)
API_TOKEN = security.install(app)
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
    if not ok:
        raise HTTPException(status_code=400, detail=msg)
    return {"ok": True, "message": msg, "live_orders_armed": engine.live_orders_armed}


@app.post("/api/live/disarm")
async def live_disarm() -> dict[str, Any]:
    ok, msg = engine.disarm_live()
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
    rows = engine.ledger.recent_ledger(limit=5000)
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


@app.post("/api/sync/start")
async def sync_start(req: SyncReq) -> dict[str, Any]:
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
    ok, msg, pid = await asyncio.to_thread(book.enter, card, asof, req.mode, make_gate(store, _broker), _broker())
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
        ok, msg = book.paper_exit(req.id, last, date.today().isoformat())
    else:
        b = _broker()
        if b is None or not getattr(b, "live_orders_armed", False):
            raise HTTPException(status_code=400, detail="Kotak not connected/armed")
        ok, msg = await asyncio.to_thread(book.live_exit, req.id, b, last)
    if not ok:
        raise HTTPException(status_code=400, detail=msg)
    return {"ok": True, "message": msg}


@app.get("/api/mode")
async def get_modes() -> dict[str, Any]:
    return {t: {"mode": modes.get_mode(store, t),
                "auto_blockers": modes.auto_blockers(t, promoted=_promoted(), health=_health(), data_fresh=_health() != "STALE")} for t in modes.TABS}


@app.post("/api/mode/{tab}")
async def set_mode(tab: str, req: ModeReq) -> dict[str, Any]:
    ok, msg = modes.set_mode(store, tab, req.mode, promoted=_promoted(), health=_health(), data_fresh=_health() != "STALE")
    if not ok:
        raise HTTPException(status_code=409, detail=msg)
    return {"ok": True, "message": msg}


@app.post("/api/flatten_all")
async def flatten_all() -> dict[str, Any]:
    """Panic button: both tabs to MANUAL, cancel all PENDING paper/live entries. Open positions are NOT auto-sold (use Exit)."""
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
