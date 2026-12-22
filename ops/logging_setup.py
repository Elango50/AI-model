"""Structured JSON logging with rotation (logs/app.jsonl)."""
from __future__ import annotations

import json
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

LOG_PATH = Path(__file__).resolve().parents[1] / "logs" / "app.jsonl"
_SECRET_KEYS = ("token", "mpin", "password", "secret", "totp")


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        d = {"ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"), "level": record.levelname, "logger": record.name,
             "msg": record.getMessage()}
        extra = getattr(record, "ctx", None)
        if isinstance(extra, dict):
            d.update({k: ("***" if any(s in k.lower() for s in _SECRET_KEYS) else v) for k, v in extra.items()})
        if record.exc_info:
            d["exc"] = self.formatException(record.exc_info)
        return json.dumps(d, default=str)


def setup(level: int = logging.INFO, path: Path | None = None) -> logging.Logger:
    log = logging.getLogger("cockpit")
    if log.handlers:
        return log
    p = Path(path) if path else LOG_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    h = RotatingFileHandler(p, maxBytes=5_000_000, backupCount=5, encoding="utf-8")
    h.setFormatter(JsonFormatter())
    log.addHandler(h)
    log.setLevel(level)
    log.propagate = False
    return log


def get(name: str = "cockpit") -> logging.Logger:
    setup()
    return logging.getLogger(name if name.startswith("cockpit") else f"cockpit.{name}")
