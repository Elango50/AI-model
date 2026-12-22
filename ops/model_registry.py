"""Champion / challenger registry for the false-breakout model.

Layout: models/registry/false_breakout/<version>/{model.txt,report.json}; champion.json points at the live version.
A challenger replaces the champion only if it is at least as good out-of-sample (see promotion_decision).
"""
from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REG_DIR = ROOT / "models" / "registry" / "false_breakout"
LEGACY_MODEL = ROOT / "models" / "false_breakout_lgbm.txt"
LEGACY_REPORT = ROOT / "models" / "false_breakout_report.json"

MIN_AUC = 0.58            # absolute floor for any model to be live
MAX_AUC_REGRESSION = 0.01  # challenger may not be worse than champion by more than this
MIN_SEPARATION_PTS = 10.0  # false-rate(rejected) - false-rate(accepted), percentage points


def _champion_file(reg_dir: Path) -> Path:
    return reg_dir / "champion.json"


def current_champion(reg_dir: Path = REG_DIR) -> dict | None:
    f = _champion_file(reg_dir)
    if f.exists():
        meta = json.loads(f.read_text(encoding="utf-8"))
        d = reg_dir / meta["version"]
        if (d / "model.txt").exists():
            return {**meta, "model_path": str(d / "model.txt"), "report": json.loads((d / "report.json").read_text(encoding="utf-8"))}
    if LEGACY_MODEL.exists() and LEGACY_REPORT.exists():  # bootstrap: pre-registry artefacts
        return {"version": "legacy", "model_path": str(LEGACY_MODEL), "report": json.loads(LEGACY_REPORT.read_text(encoding="utf-8"))}
    return None


def promotion_decision(challenger_report: dict, champion_report: dict | None) -> tuple[bool, str]:
    auc = float(challenger_report.get("mean_oos_auc", 0))
    sep = float(challenger_report.get("rejected_false_rate_pct", 0)) - float(challenger_report.get("accepted_false_rate_pct", 0))
    if auc < MIN_AUC:
        return False, f"challenger OOS AUC {auc:.3f} < floor {MIN_AUC}"
    if sep < MIN_SEPARATION_PTS:
        return False, f"false-rate separation {sep:.1f}pts < {MIN_SEPARATION_PTS}"
    if champion_report is None:
        return True, "no champion: first model passing the floor"
    cauc = float(champion_report.get("mean_oos_auc", 0))
    if auc + MAX_AUC_REGRESSION < cauc:
        return False, f"challenger AUC {auc:.3f} worse than champion {cauc:.3f}"
    return True, f"challenger AUC {auc:.3f} >= champion {cauc:.3f} - {MAX_AUC_REGRESSION}"


def register(model_file: Path, report: dict, reg_dir: Path = REG_DIR) -> dict:
    """Store a new version and promote it if it qualifies. Returns {version, promoted, reason}."""
    version = datetime.now().strftime("%Y%m%d_%H%M%S")
    d = reg_dir / version
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy2(model_file, d / "model.txt")
    (d / "report.json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    champ = current_champion(reg_dir)
    ok, reason = promotion_decision(report, champ["report"] if champ else None)
    if ok:
        _champion_file(reg_dir).write_text(json.dumps({"version": version, "promoted_at": datetime.now().isoformat(timespec="seconds"),
                                                       "reason": reason}), encoding="utf-8")
    return {"version": version, "promoted": ok, "reason": reason}
