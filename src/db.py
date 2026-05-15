"""
db.py
=====
Minimal SQLite layer for the demo UI.

Scope (intentional)
-------------------
- One demo doctor (constants below).
- Five demo patients linked to that doctor (constants below).
- One table ``sessions`` — one row per locked session, with a polished
  doctor-facing JSON blob.

What this is NOT:
- Not an EHR. Patient demographics / labs / transcripts are not stored here.
- Not authentication. Plain string compare against the constants.
- Not a full audit log. Detailed per-stage developer logs live under
  ``outputs/sessions/<session_id>/session_log.json`` (see SessionLogger).

Session ID format
-----------------
``<doctor_id>__<patient_id>__S<NN>__<YYYY-MM-DD>``

Examples:
    ``Doctor001__PATIENT_002__S04__2026-05-15``

- Double-underscore (``__``) separates each major field so the parts read
  cleanly even though ``PATIENT_002`` itself contains a single underscore.
- Counter is per ``(doctor_id, patient_id)``.
- Computed from the dev-log folder (filesystem) at session-start, so abandoned
  sessions still claim a number — the DB only sees the locked subset, but no
  two attempts share a session_id.

Public surface
--------------
    verify_login(doctor_id, password) -> bool
    list_patients_for_doctor(doctor_id) -> list[str]
    next_session_id(doctor_id, patient_id) -> str
    save_session(session_id, doctor_id, patient_id, summary_json) -> None
    list_sessions(doctor_id, patient_id) -> list[dict]
    load_session(session_id) -> dict | None
"""
from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from config import CFG


# =============================================================================
# Demo constants 
# =============================================================================

DEMO_DOCTOR_ID       = "Doctor001"
DEMO_DOCTOR_PASSWORD = "GP2demo"

DEMO_PATIENT_IDS = [
    "PATIENT_001",
    "PATIENT_002",
    "PATIENT_003",
    "PATIENT_004",
    "PATIENT_005",
]


# =============================================================================
# Schema
# =============================================================================

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id    TEXT PRIMARY KEY,
    doctor_id     TEXT NOT NULL,
    patient_id    TEXT NOT NULL,
    locked_at     TEXT NOT NULL,
    summary_json  TEXT NOT NULL
);
"""


def _connect() -> sqlite3.Connection:
    """Open the DB, create the schema if missing. Idempotent."""
    CFG.PATHS.DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(CFG.PATHS.DB)
    conn.row_factory = sqlite3.Row
    conn.executescript(_SCHEMA)
    return conn


def init_db() -> Path:
    """Ensure the DB file exists with the schema applied. Returns the DB path."""
    with _connect():
        pass
    return CFG.PATHS.DB


# =============================================================================
# Auth + patient list
# =============================================================================

def verify_login(doctor_id: str, password: str) -> bool:
    """Plain string compare against the demo constants. Demo-grade by design."""
    return (
        (doctor_id or "").strip() == DEMO_DOCTOR_ID
        and (password or "") == DEMO_DOCTOR_PASSWORD
    )


def list_patients_for_doctor(doctor_id: str) -> list[str]:
    """Return the patient IDs linked to ``doctor_id``. Empty list if unknown."""
    if doctor_id == DEMO_DOCTOR_ID:
        return list(DEMO_PATIENT_IDS)
    return []


# =============================================================================
# Session ID generation — filesystem-based counter
# =============================================================================

_COUNTER_RE = re.compile(r"__S(\d+)__")


def next_session_id(doctor_id: str, patient_id: str) -> str:
    """Build the next session_id for ``(doctor_id, patient_id)``.

    Format: ``<doctor_id>__<patient_id>__S<NN>__<YYYY-MM-DD>``.

    Counter is the max ``S<NN>`` found among existing folders under
    ``outputs/sessions/`` whose name starts with ``<doctor_id>__<patient_id>__``,
    plus one. Filesystem-based so abandoned sessions still occupy a number.
    """
    prefix = f"{doctor_id}__{patient_id}__"
    sessions_dir = CFG.PATHS.SESSIONS
    sessions_dir.mkdir(parents=True, exist_ok=True)

    max_n = 0
    for entry in sessions_dir.iterdir():
        if not entry.is_dir() or not entry.name.startswith(prefix):
            continue
        m = _COUNTER_RE.search(entry.name)
        if m:
            max_n = max(max_n, int(m.group(1)))

    n = max_n + 1
    date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    return f"{doctor_id}__{patient_id}__S{n:02d}__{date}"


# =============================================================================
# Session row CRUD — save-on-lock
# =============================================================================

def save_session(
    session_id: str,
    doctor_id: str,
    patient_id: str,
    summary: dict,
) -> None:
    """Upsert the locked session row.

    ``summary`` is the polished doctor-facing dict (see ``notebooks/06`` for
    its assembly). Stored as a JSON string in ``summary_json``.
    """
    locked_at = datetime.now(timezone.utc).isoformat()
    summary_json = json.dumps(summary, ensure_ascii=False, default=str)
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO sessions (session_id, doctor_id, patient_id, locked_at, summary_json)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
                locked_at = excluded.locked_at,
                summary_json = excluded.summary_json
            """,
            (session_id, doctor_id, patient_id, locked_at, summary_json),
        )


def list_sessions(doctor_id: str, patient_id: str) -> list[dict]:
    """Return locked sessions for ``(doctor_id, patient_id)``, newest first.

    Each row: ``{session_id, locked_at, summary}`` where ``summary`` is the
    parsed JSON blob.
    """
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT session_id, locked_at, summary_json
            FROM sessions
            WHERE doctor_id = ? AND patient_id = ?
            ORDER BY locked_at DESC
            """,
            (doctor_id, patient_id),
        ).fetchall()
    return [
        {
            "session_id": r["session_id"],
            "locked_at":  r["locked_at"],
            "summary":    json.loads(r["summary_json"]),
        }
        for r in rows
    ]


def load_session(session_id: str) -> dict | None:
    """Return one session row by id or ``None`` if not present."""
    with _connect() as conn:
        row = conn.execute(
            "SELECT session_id, doctor_id, patient_id, locked_at, summary_json "
            "FROM sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()
    if row is None:
        return None
    return {
        "session_id": row["session_id"],
        "doctor_id":  row["doctor_id"],
        "patient_id": row["patient_id"],
        "locked_at":  row["locked_at"],
        "summary":    json.loads(row["summary_json"]),
    }
