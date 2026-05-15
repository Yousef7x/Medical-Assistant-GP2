"""
src.mimic
=========
MIMIC-IV lab-path package — data plumbing, feature pipeline, label-space
derivation, and runtime inference helpers.

Locked production configuration lives in
``outputs/mimic/tables/final_decision.json`` (written by
``notebooks/04_mimic_experiment.ipynb``). Full-data training and
hyperparameter tuning happen in ``notebooks/05_mimic_pipeline.ipynb``, which
imports this module's primitives.

Modules
-------
pipeline.py
    Raw MIMIC-IV / CCSR loaders, patient-level split, feature pipeline
    (multi-stat lab pivots + missingness indicators), label-space
    derivation, trained-artifact save/load, and the runtime
    ``predict_top_k`` used by the UI and benchmarks.
"""
from src.mimic.pipeline import (
    DEMO_COLS,
    align_features_labels,
    build_features,
    build_missingness_indicators,
    build_multistat_pivot,
    build_patient_split,
    build_runtime_vector,
    build_single_label_target,
    derive_label_space,
    evaluate_single_label,
    load_artifacts,
    load_ccsr_mapping,
    load_mimic_raw,
    predict_top_k,
    save_artifacts,
    select_labs_from_train,
)

__all__ = [
    "DEMO_COLS",
    "align_features_labels",
    "build_features",
    "build_missingness_indicators",
    "build_multistat_pivot",
    "build_patient_split",
    "build_runtime_vector",
    "build_single_label_target",
    "derive_label_space",
    "evaluate_single_label",
    "load_artifacts",
    "load_ccsr_mapping",
    "load_mimic_raw",
    "predict_top_k",
    "save_artifacts",
    "select_labs_from_train",
]
