"""
src.mimic.pipeline
==================
MIMIC-IV lab-path data plumbing + runtime helpers.

Responsibilities
----------------
1. Raw MIMIC-IV / CCSR loaders     (csv -> DataFrames + ICD-10 -> CCSR mapping)
2. Patient-level split             (deterministic 70/15/15 by subject_id)
3. Feature pipeline                (8-stat lab pivots + missingness indicators)
4. Label-space derivation          (CCSR keep-list from train only)
5. Cohort alignment                (features + labels + demographics + masks)
6. Evaluation                      (single-label top1/top3/macro_f1/weighted_f1)
7. Trained-artifact save/load      (joblib + JSON bundle)
8. Top-K + UNKNOWN inference       (one feature row -> ranked CCSR codes)

Modelling and hyper-tuning live in the notebooks
(`04_mimic_experiment.ipynb` for selection, `05_mimic_pipeline.ipynb` for
full-data training). This module only owns I/O, the deterministic transforms
applied to the raw data, and the runtime predictor.

Locked configuration (from nb 04 -> `outputs/mimic/tables/final_decision.json`):
    approach                = single_seq1
    model                   = xgb
    window_hours            = 24
    lab_presence_floor      = 0.001
    label_frac_floor        = 0.005
    label_no_lab_rate_max   = 0.30
    semantic_drop_prefixes  = []
    feature_set             = full+ind   (8-stat + missingness; no abnormality)

Artifact bundle written by save_artifacts
-----------------------------------------
    {out_dir}/mimic_best_model.pkl           fitted classifier (joblib)
    {out_dir}/mimic_best_label_encoder.pkl   LabelEncoder over CCSR codes
    {out_dir}/mimic_inference_schema.json    everything the runtime feature builder
                                             + UI need: feature_columns, kept_itemids,
                                             demo_columns, window_hours,
                                             lab_presence_floor, ccsr_desc
    {out_dir}/mimic_training_meta.json       audit-only: hyperparams, metrics,
                                             sample counts (NOT loaded at inference)
"""
from __future__ import annotations

import gc
import json
import logging
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, top_k_accuracy_score
from sklearn.preprocessing import LabelEncoder

from config import CFG

logger = logging.getLogger(__name__)

# Demographic columns appended to every feature matrix (in fixed order).
DEMO_COLS: tuple[str, ...] = ("anchor_age", "gender_F", "gender_M")


# =============================================================================
# 1. Raw loaders
# =============================================================================

def _clean(s: pd.Series) -> pd.Series:
    """Strip whitespace + outer single quotes, uppercase. Used for CCSR + ICD codes."""
    return s.fillna("").str.strip().str.strip("'").str.upper()


def load_ccsr_mapping(ccsr_path: Path | str) -> tuple[dict[str, str], dict[str, str]]:
    """Load CCSR ICD-10 -> category mapping + category -> description.

    Returns
    -------
    (icd_to_cat, ccsr_desc) : two dicts.
    """
    ccsr = pd.read_csv(ccsr_path, dtype=str)
    ccsr.columns = [c.strip().strip("'") for c in ccsr.columns]
    ccsr["icd10"]         = _clean(ccsr["ICD-10-CM CODE"])
    ccsr["ccsr_category"] = _clean(ccsr["Default CCSR CATEGORY IP"])
    ccsr["ccsr_desc"]     = _clean(ccsr["Default CCSR CATEGORY DESCRIPTION IP"])
    mapped = ccsr[(ccsr["icd10"] != "") & (ccsr["ccsr_category"] != "")]
    return (
        dict(zip(mapped["icd10"], mapped["ccsr_category"])),
        dict(zip(mapped["ccsr_category"], mapped["ccsr_desc"])),
    )


def load_mimic_raw(
    mimic_dir: Path | str,
    labevents_path: Path | str,
    icd_to_cat: dict[str, str],
    *,
    window_hours: int = 24,
) -> dict[str, Any]:
    """Load admissions / patients / diagnoses / labevents and compute the
    {window_hours}-hour post-admission lab window.

    Returns a dict with:
        admissions   : subject_id, hadm_id, admittime
        patients     : subject_id, gender, anchor_age
        dx_full      : hadm_id, icd_code, seq_num, ccsr_category   (CCSR-mapped)
        demo         : subject_id, hadm_id, anchor_age, gender_F, gender_M
        admit_map    : {hadm_id: admittime}
        labs_window  : labevents within the window  (no admittime column)
    """
    mimic_dir = Path(mimic_dir)

    admissions = pd.read_csv(
        mimic_dir / "admissions.csv.gz",
        usecols=["subject_id", "hadm_id", "admittime"],
    )
    admissions["admittime"] = pd.to_datetime(admissions["admittime"])

    patients = pd.read_csv(
        mimic_dir / "patients.csv",
        usecols=["subject_id", "gender", "anchor_age"],
    )

    dx_full = pd.read_csv(
        mimic_dir / "diagnoses_icd.csv.gz",
        usecols=["hadm_id", "icd_code", "seq_num"],
        dtype={"icd_code": str},
    )
    dx_full["icd_code"]      = dx_full["icd_code"].str.strip().str.upper()
    dx_full["ccsr_category"] = dx_full["icd_code"].map(icd_to_cat)
    # Defensive: catch silent ICD-format-mismatch (DXCCSR uses no-period codes;
    # if MIMIC ever ships a release with periods, the map would produce all-NaN
    # and `dropna` would empty dx_full silently. We require >50% of diagnosis
    # rows to map; current MIMIC-IV releases hit ~92%.
    n_total  = len(dx_full)
    n_mapped = int(dx_full["ccsr_category"].notna().sum())
    coverage = n_mapped / n_total if n_total else 0.0
    assert coverage > 0.50, (
        f"CCSR mapping covers only {coverage:.1%} of diagnoses ({n_mapped:,}/"
        f"{n_total:,}) — likely an ICD-10 format mismatch between MIMIC's "
        f"`diagnoses_icd.icd_code` and DXCCSR's `ICD-10-CM CODE` (one has "
        f"periods, the other doesn't). Inspect a few `dx_full['icd_code']` "
        f"values vs `icd_to_cat` keys."
    )
    dx_full = dx_full.dropna(subset=["ccsr_category"])

    demo = (
        admissions[["subject_id", "hadm_id"]]
        .merge(patients, on="subject_id", how="left")
        .pipe(pd.get_dummies, columns=["gender"], prefix="gender")
    )
    admit_map = dict(zip(admissions["hadm_id"], admissions["admittime"]))

    # Labevents — keep only readings within the window from each admission.
    lab = pd.read_csv(
        labevents_path,
        usecols=["hadm_id", "itemid", "charttime", "valuenum",
                 "ref_range_lower", "ref_range_upper"],
    )
    lab["charttime"] = pd.to_datetime(lab["charttime"])
    admit_df = (pd.Series(admit_map, name="admittime")
                  .rename_axis("hadm_id").reset_index())
    lab = lab.merge(admit_df, on="hadm_id", how="inner")
    mask = (
        (lab["charttime"] >= lab["admittime"]) &
        (lab["charttime"] <= lab["admittime"] + pd.Timedelta(hours=window_hours))
    )
    labs_window = lab.loc[mask].drop(columns="admittime")
    del lab, admit_df
    gc.collect()

    logger.info("MIMIC raw loaded — admissions=%s  dx=%s  labs_%dh=%s",
                admissions.shape, dx_full.shape, window_hours, labs_window.shape)

    return dict(
        admissions=admissions, patients=patients, dx_full=dx_full,
        demo=demo, admit_map=admit_map, labs_window=labs_window,
    )


# =============================================================================
# 2. Patient-level split
# =============================================================================

def build_patient_split(
    subject_ids,
    *,
    train: float = 0.70,
    val: float = 0.15,
    test: float = 0.15,
    seed: int = 42,
) -> tuple[set, set, set]:
    """Deterministic 70/15/15 split of unique subject_ids. Returns three sets."""
    assert abs((train + val + test) - 1.0) < 1e-6
    uniq = np.array(sorted(set(subject_ids)))
    rng  = np.random.default_rng(seed)
    perm = rng.permutation(uniq)
    n    = len(perm)
    n_tr = int(round(train * n))
    n_va = int(round(val   * n))
    return set(perm[:n_tr]), set(perm[n_tr:n_tr + n_va]), set(perm[n_tr + n_va:])


# =============================================================================
# 3. Feature pipeline (full+ind)
# =============================================================================

def build_multistat_pivot(labs_df: pd.DataFrame) -> pd.DataFrame:
    """8-stat aggregation per (hadm_id, itemid).

    Stats: first, last, min, max, mean, std, count, delta(=last-first).
    Output is a wide DataFrame indexed by hadm_id, columns "{itemid}__{stat}".
    """
    agg = (labs_df.groupby(["hadm_id", "itemid"])["valuenum"]
                  .agg(["first", "last", "min", "max", "mean", "std", "count"])
                  .reset_index())
    agg["delta"] = agg["last"] - agg["first"]
    parts = []
    for stat in ["first", "last", "min", "max", "mean", "std", "count", "delta"]:
        w = agg.pivot(index="hadm_id", columns="itemid", values=stat)
        w.columns = [f"{c}__{stat}" for c in w.columns]
        parts.append(w)
    return pd.concat(parts, axis=1)


def build_missingness_indicators(multistat_pivot: pd.DataFrame) -> pd.DataFrame:
    """Per-itemid binary 'was drawn at all' flag derived from the count column."""
    count_cols = [c for c in multistat_pivot.columns if c.endswith("__count")]
    ind = multistat_pivot[count_cols].notna().astype("int8")
    ind.columns = [c.replace("__count", "__present") for c in count_cols]
    return ind


def select_labs_from_train(
    multistat_pivot: pd.DataFrame,
    train_admits: set,
    presence_floor: float,
) -> list[str]:
    """Keep multi-stat columns whose underlying lab is present in
    >= `presence_floor` of TRAIN admissions. Train-only filtering — never peek at val/test.
    """
    train_subset = multistat_pivot.loc[multistat_pivot.index.isin(train_admits)]
    coverage = train_subset.notna().mean(axis=0)
    return [c for c in coverage.index if coverage[c] >= presence_floor]


def build_features(
    labs_df: pd.DataFrame,
    train_admits: set,
    *,
    presence_floor: float,
) -> tuple[pd.DataFrame, list[str], list]:
    """Build the locked feature matrix (8-stat + missingness indicators).

    Parameters
    ----------
    labs_df         : labs in the chosen window (output of `load_mimic_raw`).
    train_admits    : set of train hadm_ids — used to compute the presence floor.
    presence_floor  : min train-coverage to keep a lab.

    Returns
    -------
    feat            : DataFrame indexed by hadm_id, columns = lab_* + ind_*.
    feature_columns : list of feat columns (excludes demographics).
    kept_itemids    : sorted list of itemids that survived the floor.
    """
    # Compute the multistat pivot once; reuse for both the lab-stat block
    # and the missingness-indicator derivation (the indicators only need
    # the `__count` columns, which are inside `multistat_full`).
    multistat_full = build_multistat_pivot(labs_df)
    keep_cols = select_labs_from_train(multistat_full, train_admits, presence_floor)
    multistat = multistat_full[keep_cols].copy()
    kept_itemids = sorted({c.rsplit("__", 1)[0] for c in keep_cols})
    multistat.columns = [f"lab_{c}" for c in multistat.columns]

    ind = build_missingness_indicators(multistat_full)   # reuses the cached pivot
    ind = ind[[c for c in ind.columns if c.replace("__present", "") in kept_itemids]]
    ind.columns = [f"ind_{c}" for c in ind.columns]

    feat = pd.concat([multistat, ind], axis=1)
    return feat, list(feat.columns), kept_itemids


def build_runtime_vector(
    labs_admission_df: pd.DataFrame,
    age: float | int,
    sex: str,
    inference_schema: dict,
) -> np.ndarray:
    """One-admission feature vector ready for ``predict_top_k``.

    Inference counterpart to ``build_features``. Composes ``build_multistat_pivot``
    + ``build_missingness_indicators`` + reindex + demographics-concat into the
    canonical column order frozen at training
    (``inference_schema['feature_columns'] + inference_schema['demo_columns']``).

    Missing columns become NaN — XGBoost handles them natively, no imputation.

    Parameters
    ----------
    labs_admission_df : long-format labs for ONE admission (columns: hadm_id,
                        itemid, charttime, valuenum), already filtered to the
                        same time window the model was trained on (24h here).
    age, sex          : patient demographics (``sex`` must be 'F' or 'M').
    inference_schema  : loaded from ``mimic_inference_schema.json``.

    Returns
    -------
    np.ndarray of shape ``(len(feature_columns) + len(demo_columns),)``,
    float32, in the exact column order the model expects.
    """
    sex_upper = str(sex).upper().strip()
    if sex_upper not in ("F", "M"):
        raise ValueError(f"sex must be 'F' or 'M', got {sex!r}")
    if pd.isna(age):
        raise ValueError("age is required for MIMIC inference (got NaN)")

    # Demo fixtures save labs without hadm_id (anonymized — the demo pretends the
    # data was EHR-pulled by patient_id). build_multistat_pivot groups by
    # (hadm_id, itemid), so add a constant hadm_id if absent. Any value works
    # since we already constrain to one admission below.
    if "hadm_id" not in labs_admission_df.columns:
        labs_admission_df = labs_admission_df.assign(hadm_id=0)

    multistat_full = build_multistat_pivot(labs_admission_df)
    if len(multistat_full) > 1:
        raise ValueError(
            f"build_runtime_vector expects one admission; "
            f"got {len(multistat_full)} unique hadm_ids in labs_admission_df"
        )

    multistat = multistat_full.copy()
    multistat.columns = [f"lab_{c}" for c in multistat.columns]

    ind = build_missingness_indicators(multistat_full)
    ind.columns = [f"ind_{c}" for c in ind.columns]

    feat = pd.concat([multistat, ind], axis=1)
    feat = feat.reindex(columns=inference_schema["feature_columns"])

    # If labs_admission_df was empty, feat has zero rows — force one all-NaN row
    # so the demographics concat lines up. The model still predicts (NaN-aware tree).
    if len(feat) == 0:
        feat = pd.DataFrame([{}], columns=inference_schema["feature_columns"])

    feat["anchor_age"] = float(age)
    feat["gender_F"]   = float(sex_upper == "F")
    feat["gender_M"]   = float(sex_upper == "M")

    cols = inference_schema["feature_columns"] + inference_schema["demo_columns"]
    return feat[cols].astype("float32").to_numpy().ravel()


# =============================================================================
# 4. Label-space derivation + single-label target
# =============================================================================

def derive_label_space(
    dx_full: pd.DataFrame,
    *,
    train_admits: set,
    semantic_drops: list[str] | tuple[str, ...] = (),
    no_lab_rate_max: float | None = 0.30,
    frac_floor: float | None = 0.005,
    min_count: int | None = None,
    labs_index=None,
) -> list[str]:
    """Derive the CCSR keep-list from training set only.

    Three filters applied in order:
      1. Semantic drops by 3-letter prefix (e.g. drop OBS, MAT chapters).
      2. No-lab rate cap   — drop CCSR codes whose train admits rarely have labs.
      3. Frequency floor   — keep CCSR codes appearing in >= floor of train admits.
    """
    train_dx = dx_full[(dx_full["hadm_id"].isin(train_admits)) &
                       (dx_full["seq_num"] == 1)].copy()
    train_dx = train_dx[~train_dx["ccsr_category"].str[:3].isin(semantic_drops)]

    if labs_index is not None and no_lab_rate_max is not None:
        admit_ccsr = train_dx.set_index("hadm_id")["ccsr_category"]
        total      = admit_ccsr.value_counts()
        with_labs  = admit_ccsr[admit_ccsr.index.isin(labs_index)].value_counts()
        rate       = 1 - with_labs.reindex(total.index, fill_value=0) / total
        train_dx   = train_dx[~train_dx["ccsr_category"].isin(rate[rate >= no_lab_rate_max].index)]

    counts = train_dx["ccsr_category"].value_counts()
    if frac_floor is not None:
        floor = int(frac_floor * counts.sum())
    elif min_count is not None:
        floor = min_count
    else:
        floor = 0
    return sorted(counts[counts >= floor].index.tolist())


def build_single_label_target(
    dx_full: pd.DataFrame,
    keep_ccsr: list[str],
) -> pd.DataFrame:
    """Single-label target = seq_num == 1 (primary diagnosis), restricted to
    keep_ccsr. Returns DataFrame[hadm_id, y]."""
    sl = dx_full[(dx_full["seq_num"] == 1) &
                 (dx_full["ccsr_category"].isin(keep_ccsr))][["hadm_id", "ccsr_category"]]
    return sl.rename(columns={"ccsr_category": "y"})


# =============================================================================
# 5. Cohort alignment (features + labels + demographics + splits)
# =============================================================================

def align_features_labels(
    feat: pd.DataFrame,
    feature_columns: list[str],
    y_single: pd.DataFrame,
    demo: pd.DataFrame,
    sub_tr: set,
    sub_va: set,
    sub_te: set,
) -> dict[str, Any]:
    """Merge features + single-label targets + demographics, keep only admissions
    in any of the three patient splits, drop rows missing demographics.

    Returns a dict:
        X       : float32 ndarray (n, n_features + len(DEMO_COLS))
        y       : raw CCSR-string labels (n,)
        subj    : subject_id per row (n,)
        m_tr/m_va/m_te : boolean masks for the three splits
        feature_columns : echoed (lab_/ind_ columns, in matrix order BEFORE demos)
    """
    cohort = set(y_single["hadm_id"]) & set(feat.index)
    df = (feat.loc[list(cohort)]
            .merge(y_single.set_index("hadm_id"), left_index=True, right_index=True)
            .merge(demo.set_index("hadm_id")[["subject_id"] + list(DEMO_COLS)],
                   left_index=True, right_index=True, how="left")
            .dropna(subset=["anchor_age"]))

    X    = df[feature_columns + list(DEMO_COLS)].astype("float32").to_numpy()
    y    = df["y"].values
    subj = df["subject_id"].values
    m_tr = np.isin(subj, list(sub_tr))
    m_va = np.isin(subj, list(sub_va))
    m_te = np.isin(subj, list(sub_te))
    return dict(
        X=X, y=y, subj=subj,
        m_tr=m_tr, m_va=m_va, m_te=m_te,
        feature_columns=list(feature_columns),
    )


# =============================================================================
# 6. Evaluation
# =============================================================================

def evaluate_single_label(
    model: Any,
    X_va: np.ndarray,
    y_va_enc: np.ndarray,
    *,
    k: int = 3,
) -> tuple[dict[str, float], np.ndarray]:
    """Score a fitted classifier on (X_va, y_va_enc).

    Returns (metrics_dict, predicted_proba). Metrics: top1, top{k}, macro_f1, weighted_f1.
    """
    p    = model.predict_proba(X_va)
    pred = p.argmax(axis=1)
    metrics = {
        "top1":         round(accuracy_score(y_va_enc, pred), 4),
        f"top{k}":      round(top_k_accuracy_score(y_va_enc, p, k=k,
                              labels=np.arange(p.shape[1])), 4),
        "macro_f1":     round(f1_score(y_va_enc, pred, average="macro",
                              zero_division=0), 4),
        "weighted_f1":  round(f1_score(y_va_enc, pred, average="weighted",
                              zero_division=0), 4),
    }
    return metrics, p


# =============================================================================
# 7. Trained-artifact persistence
# =============================================================================

def save_artifacts(
    out_dir: Path | str,
    *,
    model: Any,
    label_encoder: LabelEncoder,
    feature_columns: list[str],
    kept_itemids: list,
    ccsr_desc: dict[str, str],
    window_hours: int,
    lab_presence_floor: float,
    meta: dict | None = None,
) -> dict[str, str]:
    """Save the MIMIC inference bundle (4 files). Returns {name: str-path}.

    The schema file collapses three previously-separate concerns (feature
    columns, label-space descriptions, and the relevant slice of the locked
    config) into one runtime-facing JSON. ``keep_ccsr`` is intentionally NOT
    saved — it is recoverable from ``label_encoder.classes_``.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "model":            out_dir / "mimic_best_model.pkl",
        "label_encoder":    out_dir / "mimic_best_label_encoder.pkl",
        "inference_schema": out_dir / "mimic_inference_schema.json",
        "training_meta":    out_dir / "mimic_training_meta.json",
    }
    joblib.dump(model, paths["model"])
    joblib.dump(label_encoder, paths["label_encoder"])
    paths["inference_schema"].write_text(json.dumps({
        "feature_columns":    list(feature_columns),
        "kept_itemids":       list(kept_itemids),
        "demo_columns":       list(DEMO_COLS),
        "window_hours":       int(window_hours),
        "lab_presence_floor": float(lab_presence_floor),
        "ccsr_desc":          {k: ccsr_desc.get(k, "") for k in label_encoder.classes_},
    }, indent=2, default=str))
    paths["training_meta"].write_text(json.dumps(meta or {}, indent=2, default=str))
    logger.info("MIMIC artifacts saved to %s", out_dir)
    return {k: str(v) for k, v in paths.items()}


def load_artifacts(in_dir: Path | str) -> dict:
    """Load the MIMIC inference bundle.

    The returned dict has four entries:
      model             — fitted classifier
      label_encoder     — LabelEncoder over CCSR codes
      inference_schema  — feature_columns, kept_itemids, demo_columns,
                          window_hours, lab_presence_floor, ccsr_desc
      training_meta     — audit-only training stats (may be empty)
    """
    in_dir = Path(in_dir)
    return {
        "model":            joblib.load(in_dir / "mimic_best_model.pkl"),
        "label_encoder":    joblib.load(in_dir / "mimic_best_label_encoder.pkl"),
        "inference_schema": json.loads((in_dir / "mimic_inference_schema.json").read_text()),
        "training_meta":    json.loads((in_dir / "mimic_training_meta.json").read_text()),
    }


# =============================================================================
# 8. Top-K + UNKNOWN inference
# =============================================================================

def predict_top_k(
    model: Any,
    label_encoder: LabelEncoder,
    feature_vector: np.ndarray,
    k: int = 3,
    ccsr_desc: dict[str, str] | None = None,
) -> dict:
    """Score one feature vector and return Top-K CCSR codes + UNKNOWN flag.

    Each entry carries CCSR code + description (when known). ICD-10 mapping
    is per-CCSR (one CCSR -> many ICDs) and is handled by the reasoning LLM
    via ``mimic_ccsr_to_icd.json``, not here.

    The UNKNOWN threshold is read directly from ``CFG.MIMIC.UNKNOWN_THRESHOLD``;
    not a runtime parameter. See ``config.py::_MIMIC.UNKNOWN_THRESHOLD`` for
    the rationale.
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
    threshold = CFG.MIMIC.UNKNOWN_THRESHOLD
    proba = model.predict_proba(feature_vector[None, :])[0]
    order = np.argsort(proba)[::-1][:k]
    ccsr_desc = ccsr_desc or {}

    top_k = []
    for rank, idx in enumerate(order, 1):
        code = str(label_encoder.inverse_transform([int(idx)])[0])
        top_k.append({
            "rank":       rank,
            "ccsr":       code,
            "label":      ccsr_desc.get(code, code),
            "confidence": float(proba[idx]),
        })

    top1_conf = float(proba[order[0]])
    return {
        "top_k":             top_k,
        "top1_confidence":   top1_conf,
        "unknown":           top1_conf < threshold,
        "unknown_threshold": float(threshold),
    }
