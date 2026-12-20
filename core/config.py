"""Central typed configuration loader.

Reads non-secret settings from config/settings.yaml and config/nifty100.yaml.
Loads .env via python-dotenv strictly into process memory; never prints or
exposes secret values via API serialization.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"
DATA_DIR = ROOT / "data"
LOG_DIR = ROOT / "logs"

DATA_DIR.mkdir(exist_ok=True)
LOG_DIR.mkdir(exist_ok=True)

# Load .env silently without overriding already-set OS environment variables.
load_dotenv(ROOT / ".env", override=False)


class ServerConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8000


class CapitalConfig(BaseModel):
    initial_capital: float = 100000.0
    risk_per_trade_pct: float = 0.5
    max_daily_loss_pct: float = 2.0
    max_positions: int = 5
    max_trades_per_day: int = 12
    max_per_sector_side: int = 2
    max_leverage: float = 4.0
    allow_min_qty: bool = True
    max_1share_risk_pct: float = 3.0


class CostsConfig(BaseModel):
    brokerage_per_order: float = 0.0
    stt_sell_pct: float = 0.025
    exchange_txn_pct: float = 0.00297
    sebi_pct: float = 0.0001
    stamp_buy_pct: float = 0.003
    gst_pct: float = 18.0
    slippage_bps_per_side: float = 2.0
    cost_gate_mult: float = 3.0


class SessionConfig(BaseModel):
    timezone: str = "Asia/Kolkata"
    market_open: str = "09:15"
    orb_end: str = "09:30"
    earliest_entry: str = "09:20"
    no_entry_after: str = "14:45"
    square_off_at: str = "15:15"
    market_close: str = "15:30"


class StrategyConfig(BaseModel):
    bar_scan_interval_sec: float = 3.0
    min_signal_score: float = 62.0
    orb_breakout_enabled: bool = True
    vwap_pullback_enabled: bool = True
    momentum_enabled: bool = True
    allow_short: bool = True
    rr_target: float = 1.8
    atr_stop_mult: float = 1.2
    min_rvol: float = 1.15
    market_direction_gate: bool = False
    breadth_long_min: float = 0.55
    breadth_short_max: float = 0.45
    htf_stock_trend: bool = False
    htf_nifty_trend: bool = False
    entry_start_min: int = 15       # minutes after 09:15 IST (15 = 09:30)
    entry_end_min: int = 330        # minutes after 09:15 IST (330 = 14:45)
    auto_paper_default: bool = False


class SimulatorConfig(BaseModel):
    tick_interval_ms: int = 450
    ticks_per_pulse: int = 10
    volatility_annual: float = 0.22
    speed_minutes_per_sec: float = 0.0


class ExecutionConfig(BaseModel):
    live_trading_enabled: bool = False
    live_confirm_phrase: str = "ENABLE_LIVE_ORDERS"
    kotak_segment: str = "nse_cm"
    kotak_product: str = "MIS"


class StorageConfig(BaseModel):
    duckdb_path: str = "data/cockpit.duckdb"
    log_file: str = "logs/cockpit.log"


class OllamaConfig(BaseModel):
    enabled: bool = True
    base_url: str = "http://127.0.0.1:11434"
    model: str = "qwen2.5:3b"
    timeout_sec: float = 30.0
    keep_alive: str = "0"


class MLConfig(BaseModel):
    mode: str = "shadow"           # off | shadow | gate
    min_prob: float = 0.50
    models_dir: str = "models"
    backfill_period: str = "60d"
    min_samples: int = 60
    walk_forward_folds: int = 4


class UniverseItem(BaseModel):
    symbol: str
    sector: str = "OTHER"
    base_price: float = 1000.0


class AppSettings(BaseModel):
    server: ServerConfig = Field(default_factory=ServerConfig)
    capital: CapitalConfig = Field(default_factory=CapitalConfig)
    costs: CostsConfig = Field(default_factory=CostsConfig)
    session: SessionConfig = Field(default_factory=SessionConfig)
    strategy: StrategyConfig = Field(default_factory=StrategyConfig)
    simulator: SimulatorConfig = Field(default_factory=SimulatorConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    ollama: OllamaConfig = Field(default_factory=OllamaConfig)
    ml: MLConfig = Field(default_factory=MLConfig)

    @property
    def models_path(self) -> Path:
        p = Path(self.ml.models_dir)
        return p if p.is_absolute() else ROOT / p

    @property
    def duckdb_file(self) -> Path:
        p = Path(self.storage.duckdb_path)
        return p if p.is_absolute() else ROOT / p

    @property
    def log_path(self) -> Path:
        p = Path(self.storage.log_file)
        return p if p.is_absolute() else ROOT / p


def load_settings(path: Path | None = None) -> AppSettings:
    p = path or (CONFIG_DIR / "settings.yaml")
    raw: dict[str, Any] = {}
    if p.exists():
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    settings = AppSettings.model_validate(raw)
    # Allow optional non-secret Ollama overrides from environment.
    if os.environ.get("OLLAMA_BASE_URL"):
        settings.ollama.base_url = os.environ["OLLAMA_BASE_URL"].strip()
    if os.environ.get("OLLAMA_MODEL"):
        settings.ollama.model = os.environ["OLLAMA_MODEL"].strip()
    return settings


def load_universe(path: Path | None = None) -> list[UniverseItem]:
    p = path or (CONFIG_DIR / "nifty100.yaml")
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    items = raw.get("symbols", [])
    universe = [UniverseItem.model_validate(it) for it in items]
    symbols = [item.symbol for item in universe]
    if len(symbols) != len(set(symbols)):
        raise ValueError(f"Universe file contains duplicate symbols: {p}")
    return universe


def kotak_symbol(sym: str) -> str:
    """Convert NSE cash symbol to Kotak Neo trading symbol format."""
    return f"{sym.strip().upper()}-EQ"


def load_kotak_creds_runtime() -> dict[str, str]:
    """Read Kotak Neo credentials from environment (never log or return raw dict via API)."""
    g = os.environ.get
    return {
        "consumer_key": g("KOTAK_CONSUMER_KEY", "").strip(),
        "mobile": g("KOTAK_MOBILE", "").strip(),
        "ucc": g("KOTAK_UCC", "").strip(),
        "mpin": g("KOTAK_MPIN", "").strip(),
        "environment": g("KOTAK_ENV", "prod").strip() or "prod",
        "totp_secret": g("KOTAK_TOTP_SECRET", "").strip(),
    }


def kotak_creds_status() -> dict[str, Any]:
    """Boolean-only credential presence check safe for UI/API responses."""
    c = load_kotak_creds_runtime()
    required = ("consumer_key", "mobile", "ucc", "mpin")
    missing = [k for k in required if not c[k]]
    return {
        "configured": len(missing) == 0,
        "missing": missing,
        "environment": c["environment"],
        "auto_totp_available": bool(c["totp_secret"]),
    }
