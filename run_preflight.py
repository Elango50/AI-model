"""CLI Go / No-Go preflight check for the Nifty 50 Intraday Cockpit.

Usage:
    D:\\AI-Model\\.venv\\Scripts\\python.exe run_preflight.py [--tests] [--check-ip]

Checks (strictly secret-free — .env values are NEVER read or printed):
- Core Python dependencies (including kotakneoapi / NeoAPI)
- Verified online IST market clock (local PC clock is NEVER used)
- DuckDB integrity and table row counts (read-only)
- Single-instance lock status
- Kotak .env key presence (booleans only)
- Latest ML Meta-Filter artifact & Edge Lab Holdout OOS verdict
- Optional outbound static-IP advisory (--check-ip)
- Optional unit test suite (--tests)
"""
from __future__ import annotations

import argparse
import importlib
import json
import subprocess
import sys

import duckdb

from core import clock
from core.config import DATA_DIR, load_settings, load_universe
from core.ml_filter import MetaFilter
from core.safety import _pid_alive, run_preflight_checks


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tests", action="store_true", help="Run automated unittest suite")
    ap.add_argument("--check-ip", action="store_true", help="Check outbound IP vs Kotak static-IP cache")
    args = ap.parse_args()

    settings = load_settings()
    universe = load_universe()
    results: list[tuple[str, str, str]] = []

    def out(status: str, name: str, detail: str = "") -> None:
        results.append((status, name, detail))
        print(f"[{status:4s}] {name}" + (f" - {detail}" if detail else ""))

    # 1. Dependency checks
    for mod in ("numpy", "pandas", "duckdb", "fastapi", "uvicorn", "pydantic", "yaml", "dotenv", "pyotp", "yfinance", "neo_api_client"):
        try:
            importlib.import_module(mod)
            out("OK", f"dep:{mod}")
        except Exception as e:
            out("FAIL", f"dep:{mod}", str(e))

    # 2. Universe check
    symbols = [item.symbol for item in universe]
    unique_count = len(set(symbols))
    out(
        "OK" if len(symbols) == 100 and unique_count == 100 else "WARN",
        "universe",
        f"{len(symbols)} symbols ({unique_count} unique)",
    )

    # 3. Online IST clock check
    clock.sync()

    # 4. Read-only DuckDB snapshot (safe even if cockpit server is running if not locked)
    db_stats: dict[str, int] | None = None
    edge_verdict = "NONE"
    if settings.duckdb_file.exists():
        try:
            con = duckdb.connect(str(settings.duckdb_file), read_only=True)
            db_stats = {}
            for tbl in ("bars_1m", "bars_5m_hist", "daily_context", "signals", "trades", "ml_runs", "edge_lab_runs"):
                try:
                    db_stats[tbl] = int(con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
                except Exception:
                    db_stats[tbl] = 0
            try:
                row = con.execute("SELECT verdict FROM edge_lab_runs ORDER BY ts DESC LIMIT 1").fetchone()
                if row and row[0]:
                    edge_verdict = str(row[0])
            except Exception:
                pass
            con.close()
        except Exception as e:
            out("WARN", "duckdb_read", f"DB busy/locked ({type(e).__name__}) — check running cockpit")

    if edge_verdict == "NONE":
        ep = settings.models_path / "edge_lab_latest.json"
        if ep.exists():
            try:
                edge_verdict = json.loads(ep.read_text(encoding="utf-8")).get("best_verdict", "NONE")
            except Exception:
                pass

    # 5. Lock check
    lock_file = DATA_DIR / "cockpit.lock"
    lock_live = False
    if lock_file.exists():
        try:
            pid = int(lock_file.read_text(encoding="utf-8").strip() or "0")
            lock_live = _pid_alive(pid)
            out("WARN" if lock_live else "OK", "instance_lock", f"active pid={pid}" if lock_live else "stale lock (auto-cleared on start)")
        except Exception:
            out("OK", "instance_lock", "clear")
    else:
        out("OK", "instance_lock", "free")

    # 6. Core safety preflight (omit lock duplicate since CLI checked it above)
    mf = MetaFilter(settings.ml, settings.models_path)
    pf = run_preflight_checks(
        settings,
        db_stats=db_stats,
        ml_loaded=mf.status()["loaded"],
        ml_mode=mf.mode,
        edge_verdict=edge_verdict,
        lock_held=not lock_live,
        check_ip=args.check_ip,
    )
    for c in pf["checks"]:
        if c["name"] == "Single-Instance Lock":
            continue
        out(c["status"], c["name"], c["detail"])

    # 7. Optional automated tests
    if args.tests:
        r = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"], capture_output=True, text=True)
        tail = (r.stdout + "\n" + r.stderr).strip().splitlines()[-1] if (r.stdout or r.stderr) else ""
        out("OK" if r.returncode == 0 else "FAIL", "unit_tests", tail)

    fails = sum(1 for s, _, _ in results if s == "FAIL")
    warns = sum(1 for s, _, _ in results if s == "WARN")
    print(f"\nRESULT: {'NO-GO' if fails else 'GO'} ({len(results) - fails - warns} OK, {warns} WARN, {fails} FAIL)")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
