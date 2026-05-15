"""
src.ddx.pipeline
================
DDX data plumbing + runtime feature-vector + Top-K inference helpers.

Responsibilities
----------------
1. Raw DDXPlus loaders        (JSON / CSV files -> DataFrame, dicts)
2. Demographic concat         (single source of truth for AGE/SEX layout)
3. Trained-artifact save/load (joblib + JSON bundle written to disk)
4. Top-K + UNKNOWN inference  (one feature vector -> ranked diagnoses)

Modelling, training, and threshold tuning live in the notebooks
(`01_ddx_experiment.ipynb`, `02_ddx_pipeline.ipynb`) — only file I/O,
deterministic transforms, and the runtime predictor live here.

Feature-vector layout (912 + 3 = 915 dim)
-----------------------------------------
    [ encoder.encode_one(EVIDENCES)            | 912 dim — evidence vector ]
    [ AGE                                      |   1 dim — patient age      ]
    [ SEX_F                                    |   1 dim — one-hot female   ]
    [ SEX_M                                    |   1 dim — one-hot male     ]

Demographics (AGE, SEX) are pre-known patient data — pulled with the patient
row, never extracted from dialogue or returned by the extraction LLM. Both
training (nb 02) and inference (UI notebooks, batch eval) must concat in this
exact order; `build_runtime_vector` / `build_runtime_matrix` are the only
public path that produces the model's 915-d input.

Artifact bundle written by save_artifacts
-----------------------------------------
    {out_dir}/ddx_best_model.pkl           fitted classifier (joblib)
    {out_dir}/ddx_best_label_encoder.pkl   sklearn LabelEncoder
    {out_dir}/ddx_feature_encoder.json     DDXFeatureEncoder schema (evidence only, 912 dim)
    {out_dir}/ddx_artifact_meta.json       hyperparams + metrics + n_features_total
"""
from __future__ import annotations

import ast
import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from config import CFG
from src.ddx.feature_encoder import DDXFeatureEncoder

logger = logging.getLogger(__name__)


# =============================================================================
# Raw DDXPlus loaders
# =============================================================================

def load_raw(split: str = "train") -> pd.DataFrame:
    """Load one DDXPlus split into a DataFrame.

    Parameters
    ----------
    split : 'train' | 'validate' | 'test'

    Returns
    -------
    pd.DataFrame
        One row per patient. Includes PATHOLOGY and EVIDENCES columns.

    Notes
    -----
    DDXPlus mirrors ship with three different file shapes:
        * `release_<split>_patients.csv`    — standard CSV release.
        * `release_<split>_patients.json`   — older JSON dumps.
        * `release_<split>_patients`        — no extension, content is CSV.

    We try the three filenames in order, then sniff the first 2 KB to decide
    JSON vs CSV. List-typed columns (EVIDENCES, DIFFERENTIAL_DIAGNOSIS) come
    out as stringified Python lists in the CSV release; we re-parse them.

    Sub-sampling is the caller's job (`df.sample(n=...)`) — this loader is a
    pure I/O primitive.
    """
    base = CFG.PATHS.DDXPLUS / f"release_{split}_patients"
    candidates = [base.with_suffix(".csv"), base.with_suffix(".json"), base]
    fname = next((p for p in candidates if p.exists()), None)
    if fname is None:
        raise FileNotFoundError(
            f"DDXPlus {split} split not found. Tried:\n"
            + "\n".join(f"  {p}" for p in candidates)
            + "\nCheck CFG.PATHS.DDXPLUS in config.py."
        )
    logger.info("Loading DDXPlus %s split from %s", split, fname.name)

    with open(fname) as fh:
        head = fh.read(2048).lstrip()
    is_json = head.startswith("{") or head.startswith("[")

    if is_json:
        with open(fname) as fh:
            data = json.load(fh)
        df = pd.DataFrame.from_dict(data, orient="index").reset_index(drop=True)
    else:
        df = pd.read_csv(fname)
        for col in ("EVIDENCES", "DIFFERENTIAL_DIAGNOSIS"):
            if col in df.columns:
                df[col] = df[col].apply(_parse_list_col)

    logger.info("  %d patients, columns: %s", len(df), list(df.columns))
    return df


def load_evidence_meta() -> dict:
    """Load `release_evidences.json` — full evidence metadata (questions, codes, values)."""
    path = CFG.PATHS.DDXPLUS / "release_evidences.json"
    if not path.exists():
        raise FileNotFoundError(f"DDXPlus metadata not found at {path}")
    with open(path) as fh:
        return json.load(fh)


def load_condition_meta() -> dict:
    """Load `release_conditions.json` — pathology metadata (ICD codes, etc.)."""
    path = CFG.PATHS.DDXPLUS / "release_conditions.json"
    if not path.exists():
        raise FileNotFoundError(f"DDXPlus metadata not found at {path}")
    with open(path) as fh:
        return json.load(fh)


def build_icd_map(condition_meta: dict) -> dict[str, str]:
    """Build `{condition_name -> icd10_code}` from condition metadata."""
    return {name: meta.get("icd10-id", "") for name, meta in condition_meta.items()}


# =============================================================================
# Demographic features (AGE + SEX one-hot)
# =============================================================================
# AGE / SEX are patient-record data — never extracted from dialogue. They
# concat onto the evidence vector in this fixed order at both training and
# inference. The helpers below are the single source of truth; consumers
# must not hand-roll the concat.

DEMO_FEATURE_NAMES: tuple[str, ...] = ("AGE", "SEX_F", "SEX_M")


def _demo_vector(age: float | int, sex: str) -> np.ndarray:
    """Build the 3-d demographic feature in canonical order [AGE, SEX_F, SEX_M].

    Strict: raises if ``sex`` isn't 'F' / 'M' or if ``age`` is NaN. Missing
    demographics must be handled by the caller.
    """
    if pd.isna(age):
        raise ValueError("AGE is required for DDX inference (got NaN)")
    sex_upper = str(sex).upper().strip()
    if sex_upper not in ("F", "M"):
        raise ValueError(f"sex must be 'F' or 'M', got {sex!r}")
    return np.array([
        float(age),
        float(sex_upper == "F"),
        float(sex_upper == "M"),
    ], dtype="float32")


def build_runtime_vector(
    encoder: DDXFeatureEncoder,
    evidence_tokens: list[str],
    age: float | int,
    sex: str,
) -> np.ndarray:
    """One-patient feature vector (n_evidence + 3 dim).

    Used by inference helpers (`03_ui_incremental`, `06_end_to_end_demo`,
    the experimental validation notebooks). Output is what `predict_top_k`
    expects — callers should never hand-roll the concat.
    """
    vec_ev, _ = encoder.encode_one(evidence_tokens)
    return np.concatenate([vec_ev, _demo_vector(age, sex)]).astype("float32")


def build_runtime_vector_from_dict(
    encoder: DDXFeatureEncoder,
    ev_dict: dict,
    age: float | int,
    sex: str,
) -> np.ndarray:
    """One-patient feature vector (n_evidence + 3 dim) from a typed evidence dict.

    Inference counterpart to ``build_runtime_vector`` for the v2 extractor
    path: ``extract_evidence_from_transcript`` / ``_from_audio`` return a
    typed dict like ``{"E_55": 1, "E_22": 7, "E_77": "V_3"}``. This helper
    combines that dict with demographics into the canonical 915-d layout
    the trained model expects.

    Used by the UI notebooks (`03_ui_incremental`, `06_end_to_end_demo`)
    on the v2-extractor path.
    """
    vec_ev, _ = encoder.encode_from_llm_output(ev_dict)
    return np.concatenate([vec_ev, _demo_vector(age, sex)]).astype("float32")


def build_runtime_matrix(
    encoder: DDXFeatureEncoder,
    df: pd.DataFrame,
) -> np.ndarray:
    """Batch feature matrix for training / batch eval.

    Expects `df` with EVIDENCES (list-of-tokens), AGE (numeric), and SEX
    ('F'|'M') columns. Used by `02_ddx_pipeline.ipynb`.
    """
    X_ev = encoder.encode_batch(df["EVIDENCES"].tolist())
    demo = np.stack([_demo_vector(a, s) for a, s in zip(df["AGE"], df["SEX"])])
    return np.hstack([X_ev, demo]).astype("float32")


# =============================================================================
# Trained-artifact persistence
# =============================================================================

def save_artifacts(
    out_dir: Path | str,
    *,
    model: Any,
    label_encoder: Any,
    feature_encoder: DDXFeatureEncoder,
    meta: dict | None = None,
) -> dict[str, str]:
    """Save model + label encoder + feature-encoder schema + metadata.

    Parameters
    ----------
    out_dir         : artifacts directory (created if missing)
    model           : fitted classifier (anything joblib can pickle)
    label_encoder   : sklearn LabelEncoder fit on PATHOLOGY
    feature_encoder : DDXFeatureEncoder with built schema
    meta            : free-form dict — should include hyperparams, n_features,
                      n_classes, training notes, for traceability. Numpy
                      scalars (np.int64 / np.float64) must be pre-cast to
                      native Python types; the json.dumps `default=str`
                      fallback would silently coerce them to strings,
                      breaking type round-trip on load.

    Returns
    -------
    dict[str, str]  paths of written files (str-cast for easy logging)
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "model":           out_dir / "ddx_best_model.pkl",
        "label_encoder":   out_dir / "ddx_best_label_encoder.pkl",
        "feature_encoder": out_dir / "ddx_feature_encoder.json",
        "meta":            out_dir / "ddx_artifact_meta.json",
    }
    joblib.dump(model, paths["model"])
    joblib.dump(label_encoder, paths["label_encoder"])
    feature_encoder.save(paths["feature_encoder"])
    paths["meta"].write_text(json.dumps(meta or {}, indent=2, default=str))
    logger.info("DDX artifacts saved to %s", out_dir)
    return {k: str(v) for k, v in paths.items()}


def load_artifacts(in_dir: Path | str) -> dict:
    """Load a saved DDX artifact bundle.

    Returns
    -------
    dict with keys: model, label_encoder, feature_encoder, meta
    """
    in_dir = Path(in_dir)
    return {
        "model":           joblib.load(in_dir / "ddx_best_model.pkl"),
        "label_encoder":   joblib.load(in_dir / "ddx_best_label_encoder.pkl"),
        "feature_encoder": DDXFeatureEncoder.load(in_dir / "ddx_feature_encoder.json"),
        "meta":            json.loads((in_dir / "ddx_artifact_meta.json").read_text()),
    }


# =============================================================================
# Top-K + UNKNOWN inference
# =============================================================================

def predict_top_k(
    model: Any,
    label_encoder: Any,
    feature_vector: np.ndarray,
    k: int = 3,
    icd_map: dict[str, str] | None = None,
) -> dict:
    """Score one feature vector and return Top-K diagnoses + UNKNOWN flag.

    The UNKNOWN threshold is read directly from ``CFG.DDX.UNKNOWN_THRESHOLD``;
    not a runtime parameter. See ``config.py::_DDX.UNKNOWN_THRESHOLD`` for the
    rationale.

    Parameters
    ----------
    model         : fitted classifier with ``predict_proba``
    label_encoder : sklearn LabelEncoder fit on PATHOLOGY (provides class names)
    feature_vector: 1-D array, shape (n_features,)
    k             : number of top diagnoses to return
    icd_map       : optional {condition_name -> ICD10}; missing names get "".

    Returns
    -------
    dict
        top_k             : [{rank, label, confidence, icd}, ...]   (length k)
        top1_confidence   : float
        unknown           : bool
        unknown_threshold : float (echoed for audit / logging)
    """
    if not hasattr(model, "predict_proba"):
        raise TypeError(
            f"Model {type(model).__name__} has no predict_proba — "
            "required for Top-K + UNKNOWN."
        )
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if feature_vector.ndim != 1:
        raise ValueError(
            f"feature_vector must be 1-D, got shape {feature_vector.shape}"
        )
    threshold = CFG.DDX.UNKNOWN_THRESHOLD
    proba = model.predict_proba(feature_vector[None, :])[0]
    order = np.argsort(proba)[::-1][:k]
    icd_map = icd_map or {}

    top_k = []
    for rank, idx in enumerate(order, 1):
        label = str(label_encoder.inverse_transform([int(idx)])[0])
        top_k.append({
            "rank":       rank,
            "label":      label,
            "confidence": float(proba[idx]),
            "icd":        icd_map.get(label, ""),
        })

    top1_conf = float(proba[order[0]])
    return {
        "top_k":             top_k,
        "top1_confidence":   top1_conf,
        "unknown":           top1_conf < threshold,
        "unknown_threshold": float(threshold),
    }


# =============================================================================
# Internal helpers
# =============================================================================

def _parse_list_col(val: Any) -> list:
    """Convert a stringified Python list (CSV cell) into a real list.

    DDXPlus CSV stores list-typed columns (EVIDENCES, DIFFERENTIAL_DIAGNOSIS)
    as their `repr()` — e.g. "['E_55', 'E_22_@_7']". `ast.literal_eval` parses
    it back without executing arbitrary code. Already-parsed lists pass
    through; NaN / empty cells become `[]`.
    """
    if isinstance(val, list):
        return val
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return []
    try:
        parsed = ast.literal_eval(val)
        return parsed if isinstance(parsed, list) else []
    except (ValueError, SyntaxError, TypeError):
        return []
