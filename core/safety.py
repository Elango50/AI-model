"""Production safety primitives: single-instance PID lock, atomic JSON state, and preflight checks."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import requests

from . import clock
from .config import AppSettings, DATA_DIR, kotak_creds_status


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        if os.name == "nt":
            import ctypes
            h = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))
            if not h:
                return False
            # Verify exit code is STILL_ACTIVE (259)
            code = ctypes.c_ulong()
            ok = ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
            ctypes.windll.kernel32.CloseHandle(h)
            return bool(ok and code.value == 259)
        os.kill(pid, 0)
        return True
    except Exception:
        return False


class InstanceLock:
    """Exclusive single-instance lock file preventing duplicate order-routing processes."""

    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path else (DATA_DIR / "cockpit.lock")
        self.held = False

    def acquire(self) -> tuple[bool, str]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        me = os.getpid()
        for _ in range(2):
            try:
                fd = os.open(str(self.path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(str(me))
                self.held = True
                return True, f"acquired (pid={me})"
            except FileExistsError:
                try:
                    other = int(self.path.read_text(encoding="utf-8").strip() or "0")
                except Exception:
                    other = 0
                if other == me:
                    self.held = True
                    return True, f"re-entered (pid={me})"
                if other and _pid_alive(other):
                    return False, f"already held by running process pid={other}"
                # Stale lock from a crashed process — remove safely and retry once
                try:
                    self.path.unlink()
                except Exception:
                    return False, f"cannot clear stale lock at {self.path}"
        return False, f"unable to acquire lock at {self.path}"

    def release(self) -> None:
        if not self.held:
            return
        try:
            if self.path.exists():
                cur = int(self.path.read_text(encoding="utf-8").strip() or "0")
                if cur == os.getpid():
                    self.path.unlink()
        except Exception:
            pass
        finally:
            self.held = False


def save_state_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Crash-safe atomic write via temp file + os.replace()."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(str(tmp), str(path))


def load_state_file(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def outbound_ip_check(cache_path: Path | None = None, timeout: float = 4.0) -> dict[str, Any]:
    """Advisory check comparing outbound IP against last observed IP (Kotak static-IP rule)."""
    f_ip = cache_path or (DATA_DIR / "last_ip.txt")
    try:
        ip = requests.get("https://api.ipify.org", timeout=timeout).text.strip()
        prev = f_ip.read_text(encoding="utf-8").strip() if f_ip.exists() else None
        f_ip.parent.mkdir(parents=True, exist_ok=True)
        f_ip.write_text(ip, encoding="utf-8")
        if prev is None:
            return {"status": "WARN", "ip": ip, "detail": f"First recorded IP {ip} — confirm it is whitelisted in Kotak Neo"}
        if prev != ip:
            return {"status": "WARN", "ip": ip, "detail": f"IP CHANGED {prev} -> {ip} — re-whitelist before live orders (100008/1037)"}
        return {"status": "OK", "ip": ip, "detail": f"{ip} (unchanged since last check)"}
    except Exception as e:
        return {"status": "WARN", "ip": None, "detail": f"IP check unavailable ({type(e).__name__})"}


def run_preflight_checks(
    settings: AppSettings,
    *,
    db_stats: dict[str, int] | None = None,
    ml_loaded: bool = False,
    ml_mode: str = "shadow",
    edge_verdict: str = "NONE",
    lock_held: bool = False,
    check_ip: bool = False,
) -> dict[str, Any]:
    """Return structured, secret-free GO / WARN / NO-GO checklist."""
    checks: list[dict[str, str]] = []

    def add(name: str, status: str, detail: str) -> None:
        checks.append({"name": name, "status": status, "detail": detail})

    # 1. Verified online IST clock
    cst = clock.status()
    add(
        "Online IST Market Clock",
        "OK" if cst["synced"] else "FAIL",
        f"{clock.hms()} IST · {cst['detail']}" if cst["synced"] else cst["detail"],
    )

    # 2. Risk guardrails sanity
    r_issues = []
    if settings.capital.risk_per_trade_pct > 2.0:
        r_issues.append("risk_per_trade > 2%")
    if settings.capital.max_daily_loss_pct > 5.0:
        r_issues.append("max_daily_loss > 5%")
    if settings.capital.max_leverage > 5.0:
        r_issues.append("max_leverage > 5x")
    add(
        "Risk Guardrails",
        "OK" if not r_issues else "FAIL",
        "; ".join(r_issues) if r_issues else f"{settings.capital.risk_per_trade_pct}%/trd, -{settings.capital.max_daily_loss_pct}% day limit, {settings.capital.max_leverage}x max",
    )

    # 3. Single-instance lock
    add("Single-Instance Lock", "OK" if lock_held else "WARN", "Held by current process" if lock_held else "Not acquired")

    # 4. Kotak credentials (boolean presence ONLY — zero values ever read/returned)
    kc = kotak_creds_status()
    add(
        "Kotak .env Credentials",
        "OK" if kc["configured"] else "WARN",
        f"Present (env={kc['environment']}, auto_totp={'yes' if kc['auto_totp_available'] else 'manual'})"
        if kc["configured"]
        else f"Missing for live: {', '.join(kc['missing'])} (PAPER/yfinance unaffected)",
    )

    # 5. Market-data readiness (data/market_data.duckdb)
    if db_stats:
        add(
            "Market Data Store",
            "OK" if db_stats.get("bars_5m", 0) > 0 else "WARN",
            f"5m_bars={db_stats.get('bars_5m', 0)}, symbols={db_stats.get('symbols', 0)}, sessions={db_stats.get('sessions', 0)}, latest={db_stats.get('latest_day', '-')}",
        )

    # 6. ML Meta-Filter
    add(
        "ML Meta-Filter",
        "OK" if ml_loaded else "WARN",
        f"Loaded (mode={ml_mode})" if ml_loaded else "No artifact loaded yet",
    )

    # 7. Edge Lab Holdout promotion verdict
    add(
        "Intraday Model Gate",
        "OK" if edge_verdict == "PASS" else "WARN",
        f"Holdout verdict: {edge_verdict}" + (" (keep live trading OFF until PASS)" if edge_verdict != "PASS" else ""),
    )

    # 8. Outbound IP advisory
    if check_ip:
        ip_res = outbound_ip_check()
        add("Static-IP Advisory", ip_res["status"], ip_res["detail"])

    fails = sum(1 for c in checks if c["status"] == "FAIL")
    warns = sum(1 for c in checks if c["status"] == "WARN")
    overall = "NO-GO" if fails else ("WARN" if warns else "GO")
    return {"overall": overall, "fails": fails, "warns": warns, "checks": checks}
