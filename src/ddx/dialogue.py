"""
src.ddx.dialogue

Purpose:
    Wrapper around the vendored DDXPlus dialogue converter
    (src/ddx/ddxplus_dialogue.py). Lets benchmark code generate a
    Doctor:/Patient: transcript for one in-memory DataFrame row instead
    of using the upstream CSV-to-TSV script.

Main functions:
    - row_to_dialogue(row): Take one DDXPlus patient row, return the
      official simulated consultation transcript.

Notes:
    - Upstream Patient.__init__ runs eval() on the EVIDENCES cell. Our
      load_raw already parsed it into a list, so we re-stringify with
      repr() before passing the record in.
    - Evidences(...) mutates the loaded JSON in place, so we cache one
      instance per process via functools.lru_cache.
"""
from __future__ import annotations

from functools import lru_cache

import pandas as pd

from config import CFG
from src.ddx.ddxplus_dialogue import Patient, Evidences


@lru_cache(maxsize=1)
def _evidences() -> Evidences:
    """Lazy-load + cache the official Evidences object (mutates JSON in place)."""
    return Evidences(str(CFG.PATHS.DDXPLUS / "release_evidences.json"))


def row_to_dialogue(row: pd.Series) -> str:
    """Generate the official DDXPlus simulated consultation for one patient.

    Parameters
    ----------
    row : pd.Series
        A row from `load_raw(...)`. Must have AGE, SEX, PATHOLOGY, EVIDENCES
        (real Python list), INITIAL_EVIDENCE, DIFFERENTIAL_DIAGNOSIS columns.

    Returns
    -------
    str  multi-block transcript:
         * "Patient Information"  — sex, age, self-report
         * "Inquiries Dialogue"   — Doctor:/Patient: Q&A turns
    """
    ev = _evidences()
    record = [
        row["AGE"],
        row["DIFFERENTIAL_DIAGNOSIS"],   # not used by Patient.__init__
        row["SEX"],
        row["PATHOLOGY"],
        repr(row["EVIDENCES"]),          # re-stringified for upstream eval()
        row["INITIAL_EVIDENCE"],
    ]
    return ev.simulate_conversation(Patient(record))
