"""
src.session_logger
==================
Per-session developer log — persists all structured JSON artifacts produced
at each pipeline stage for developer review, refinement, and future training.

Top-level fields
----------------
``doctor_id``, ``patient_id``, ``session_id``, ``created_at`` (ISO-8601 UTC,
second precision), and ``stages`` — populated by ``__init__``.

Logged per stage
----------------
- session_init: demographics snapshot
- extraction: source (audio vs canned), transcript, audio path (stable copy),
  evidence dict
- ddx_output: DDX predict_top_k result + UNKNOWN state + vector summary
- lab_output: lab predict_top_k result + UNKNOWN state + vector summary
- candidate_selection: doctor's checked candidates across speech / lab / manual
- reasoning: full annotate_candidates return (all PubMed citations, errors)
- final_diagnosis: doctor's locked diagnoses
- errors: per-stage exceptions (best-effort)

Usage
-----
    from src.session_logger import SessionLogger

    log = SessionLogger(doctor_id="Doctor001", patient_id="P123", session_id="S456")
    log.record_extraction(artifact)
    log.update_and_save()         # safe to call after every stage
    ...
    log.save()                    # final write
"""

from __future__ import annotations

import copy
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import CFG

logger = logging.getLogger(__name__)


def _now_iso() -> str:
    """ISO-8601 UTC timestamp with second precision (no microseconds)."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


class SessionLogger:
    """Accumulates and persists all stage artifacts for one diagnostic session."""

    def __init__(
        self,
        doctor_id: str,
        patient_id: str,
        session_id: str,
        base_dir: Path | None = None,
    ) -> None:
        self.doctor_id = doctor_id
        self.patient_id = patient_id
        self.session_id = session_id
        self.base_dir = base_dir or CFG.PATHS.SESSIONS / session_id
        self.base_dir.mkdir(parents=True, exist_ok=True)

        self._log: dict[str, Any] = {
            "doctor_id":  doctor_id,
            "patient_id": patient_id,
            "session_id": session_id,
            "created_at": _now_iso(),
            "stages": {},
        }

    # ------------------------------------------------------------------
    # Stage recording methods
    # ------------------------------------------------------------------

    def record_session_init(self, artifact: dict) -> None:
        """Log session start: doctor / patient / session IDs + demographics."""
        self._log["stages"]["session_init"] = artifact

    def record_extraction(self, artifact: dict) -> None:
        """Log speech extraction output: source, transcript, audio path, ev_dict."""
        self._log["stages"]["extraction"] = artifact

    def record_ddx_output(self, artifact: dict) -> None:
        """Log DDX Top-K output and UNKNOWN state."""
        self._log["stages"]["ddx_output"] = artifact

    def record_lab_output(self, artifact: dict) -> None:
        """Log lab Top-K output, UNKNOWN state, and SHAP outputs."""
        self._log["stages"]["lab_output"] = artifact

    def record_candidate_selection(self, artifact: dict) -> None:
        """Log doctor selections, exclusions, and manual diagnoses."""
        self._log["stages"]["candidate_selection"] = artifact

    def record_reasoning(self, artifact: dict) -> None:
        """Log reasoning LLM prompt inputs, output JSON, and PubMed evidence."""
        self._log["stages"]["reasoning"] = artifact

    def record_final_diagnosis(self, artifact: dict) -> None:
        """Log final locked diagnosis/diagnoses and source (model vs manual)."""
        self._log["stages"]["final_diagnosis"] = artifact

    def record_error(self, stage: str, error: Exception, fatal: bool = False) -> None:
        """Append a stage-level error to the session error log."""
        self._log.setdefault("errors", []).append({
            "timestamp": _now_iso(),
            "stage": stage,
            "error_type": type(error).__name__,
            "message": str(error),
            "fatal": fatal,
        })

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self) -> Path:
        """Write the full session log to disk as JSON."""
        path = self.base_dir / "session_log.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        # default=str handles numpy ints/floats, Paths, Timestamps without crashing.
        path.write_text(json.dumps(self._log, indent=2, ensure_ascii=False, default=str))
        logger.info("Session log saved: %s", path)
        return path

    def update_and_save(self) -> Path:
        """Re-save after each stage so partial progress survives mid-run exits."""
        return self.save()

    def get_log(self) -> dict:
        """Return a deep copy of the current in-memory log dict (safe to mutate)."""
        return copy.deepcopy(self._log)
