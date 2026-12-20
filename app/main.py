"""FastAPI server for the gated Nifty 100 intraday trading cockpit.

Starts with MOCK quotes; live order routes require a connected and armed Kotak session.
Broadcasts cockpit state over WebSocket `/ws/cockpit`.
"""
from __future__ import annotations

import asyncio
import csv
import io
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from core.screener_engine import CoPilotEngine

STATIC_DIR = Path(__file__).resolve().parent / "static"
engine = CoPilotEngine(feed_mode="MOCK")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    engine.start()
    try:
        yield
    finally:
        engine.shutdown()


app = FastAPI(title="Nifty 100 Intraday Trading Cockpit", version="3.0.0", lifespan=lifespan)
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
    return FileResponse(
        str(STATIC_DIR / "index.html"),
        headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
    )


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


@app.websocket("/ws/cockpit")
async def ws_cockpit(ws: WebSocket) -> None:
    await ws.accept()
    try:
        while True:
            await ws.send_json(engine.snapshot())
            await asyncio.sleep(0.8)
    except WebSocketDisconnect:
        return
    except Exception:
        return
