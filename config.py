"""
config.py
=========
Project-wide configuration: paths, env-loaded secrets, runtime toggles, and
a small set of validated constants shared across many call sites.

Scope rule (read this before adding to this file)
-------------------------------------------------
`config.py` exists for four kinds of values:

1. **Paths** — must be portable (local Drive vs Colab vs teammate's machine).
2. **Secrets / env vars** — `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`,
   `ENTREZ_API_KEY`. Loaded via `os.getenv` so they never land in the repo.
3. **Runtime toggles** — e.g. `_LLM.PROVIDER` (openai / anthropic).
4. **Validated multi-call-site constants** — e.g. `_DDX.UNKNOWN_THRESHOLD`,
   `_DDX.RANDOM_SEED`. Single source of truth so reproducibility doesn't
   drift between modules.

What does **not** belong here:

* Single-consumer fixed defaults — they live as module-level constants next
  to the function that uses them. Examples:
  - The default Whisper model lives in `src/llm/whisper.py`.
  - The default LLM model / temperature / max_tokens live in
    `src/llm/providers.py`.
  - The default log level lives in `src/utils/logging_utils.py`.
* Filename literals owned by one module's bundle layout — they live next to
  the save/load code that owns the bundle. The DDX bundle filenames live
  in `src/ddx/pipeline.py`.

Adding "just in case" attrs creates indirection callers have to chase and
silently rots when the consumer drifts. If a value has one consumer and a
fixed default, keep it inline at the consumer.

Usage
-----
    from config import CFG

    model_path = CFG.PATHS.ARTIFACTS / "ddx_best_model.pkl"
    table_dir  = CFG.PATHS.DDX_TABLES               # outputs/ddx/tables/
    bench_dir  = CFG.PATHS.BENCHMARK_TABLES         # outputs/benchmarks/tables/
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── Root ─────────────────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parent


class _Paths:
    """Directory layout.

    Output directories follow ``outputs/<module>/<kind>/`` where module is
    one of {ddx, mimic, llm, benchmarks, validation, external_validation}
    and kind is one of {tables, figures, predictions}.

    Per-module attributes below are the canonical entry points so call sites
    are explicit about which module owns the artifact. ``output_dir()`` and
    ``external_validation_dir()`` cover ad-hoc lookups when the
    (module, kind) pair is decided at runtime. ``ensure_all()`` creates every
    output directory in one go (handy at app start).
    """

    # ----- inputs / artifacts -----
    ROOT      = ROOT_DIR
    DATA      = ROOT_DIR / "data"
    RAW       = ROOT_DIR / "data" / "raw"
    PROCESSED = ROOT_DIR / "data" / "processed"
    ARTIFACTS = ROOT_DIR / "data" / "artifacts"
    # DDXPlus lives in a sibling folder of the project — works on both Colab and local Drive.
    DDXPLUS            = ROOT_DIR.parent / "Medical Assistant Datasets" / "DDXPlus Dataset"
    # Fareez 2022 simulated patient-physician interviews — Whisper external validation.
    SIM_MED_INTERVIEWS = ROOT_DIR.parent / "Medical Assistant Datasets" / "Simulated patient-physician medical interviews"
    # MIMIC-IV HOSP module subset used for the lab path (admissions, patients, diagnoses, labevents).
    # Loaders in src/mimic/pipeline.py expect: admissions.csv.gz, patients.csv,
    # diagnoses_icd.csv.gz, labevents.csv directly under this folder.
    MIMIC              = ROOT_DIR.parent / "Medical Assistant Datasets" / "MIMIC-IV" / "Subset For Medical Assitant"
    # AHRQ DXCCSR mapping CSV (ICD-10-CM → CCSR category, v2026-1).
    CCSR               = ROOT_DIR.parent / "Medical Assistant Datasets" / "DXCCSR-v2026-1" / "DXCCSR_v2026-1.csv"
    NOTEBOOKS          = ROOT_DIR / "notebooks"
    SRC       = ROOT_DIR / "src"

    # ----- outputs root -----
    OUTPUTS = ROOT_DIR / "outputs"

    # ----- per-module output directories -----
    DDX_TABLES        = OUTPUTS / "ddx" / "tables"
    DDX_FIGURES       = OUTPUTS / "ddx" / "figures"
    DDX_PREDICTIONS   = OUTPUTS / "ddx" / "predictions"

    MIMIC_TABLES       = OUTPUTS / "mimic" / "tables"
    MIMIC_FIGURES      = OUTPUTS / "mimic" / "figures"
    MIMIC_PREDICTIONS  = OUTPUTS / "mimic" / "predictions"

    LLM_TABLES         = OUTPUTS / "llm" / "tables"
    LLM_FIGURES        = OUTPUTS / "llm" / "figures"
    LLM_PREDICTIONS    = OUTPUTS / "llm" / "predictions"

    # Comparative benchmarks (encoder shootouts, method head-to-head, rep benchmarks).
    BENCHMARK_TABLES  = OUTPUTS / "benchmarks" / "tables"
    BENCHMARK_FIGURES = OUTPUTS / "benchmarks" / "figures"

    # Scale-validation runs (locked-config confirmation at bigger N, internal data).
    VALIDATION_TABLES  = OUTPUTS / "validation" / "tables"
    VALIDATION_FIGURES = OUTPUTS / "validation" / "figures"

    # External-data evaluation (real-world datasets the model wasn't trained on).
    # Convention: outputs/external_validation/<dataset>/<kind>/
    EXTERNAL_VALIDATION = OUTPUTS / "external_validation"

    # Cross-pipeline session logs. One folder per session_id regardless of which
    # pipelines fired (speech / lab / reasoning). The session log isn't
    # module-owned — it's session-owned. SessionLogger defaults here.
    SESSIONS = OUTPUTS / "sessions"

    # Demo DB (SQLite). Doctor login, doctor↔patient links via constants,
    # one row per locked session with a polished doctor-facing summary blob.
    # See src/db.py.
    DB = ROOT_DIR / "data" / "app.db"

    def output_dir(self, module: str, kind: str = "tables") -> Path:
        """Return ``outputs/<module>/<kind>/`` and create it if missing.

        For ad-hoc lookups when the (module, kind) pair is decided at runtime.
        Prefer the explicit attributes above when the path is known statically.
        """
        p = self.OUTPUTS / module / kind
        p.mkdir(parents=True, exist_ok=True)
        return p

    def external_validation_dir(self, dataset: str, kind: str = "tables") -> Path:
        """Return ``outputs/external_validation/<dataset>/<kind>/`` (auto-created)."""
        p = self.EXTERNAL_VALIDATION / dataset / kind
        p.mkdir(parents=True, exist_ok=True)
        return p

    def ensure_all(self) -> None:
        """Create every output directory listed above. Cheap, idempotent."""
        for attr in dir(self):
            if attr.startswith("_") or not attr.isupper():
                continue
            v = getattr(self, attr)
            if isinstance(v, Path):
                v.mkdir(parents=True, exist_ok=True)


class _DDX:
    """DDXPlus / speech-path settings.

    DDXPlus ships pre-split (train / validate / test) — no train/val/test
    proportions live here. ``_MIMIC`` has them because MIMIC must be
    partitioned fresh.

    Saved-artifact filenames live next to the save/load code in
    `src/ddx/pipeline.py` (the only writer of the bundle). Keeping them
    there avoids drift between definition and use.
    """

    # Training
    RANDOM_SEED: int         = 42

    # UNKNOWN confidence threshold (top-1 vs threshold).
    # Hand-picked, not data-derived: well above 1/49 ≈ 0.02 (random), well below
    # the ≥0.999 confidence the model assigns on gold inputs. Gold confidences
    # cluster too tightly near 1.0 to derive a threshold from a correct/wrong
    # split. Real-audio sanity check: URTI top-1 = 0.970, Bronchitis = 0.935 —
    # neither tripped 0.15. The 30-case Whisper external validation didn't trip
    # it either. In practice it rarely fires.
    UNKNOWN_THRESHOLD: float = 0.15


class _MIMIC:
    """Lab / MIMIC settings."""

    RANDOM_SEED: int         = 42

    # UNKNOWN confidence threshold (top-1 vs threshold).
    # Data-derived from nb 05's test-set confidence stats:
    #   top1_conf_correct_p10 = 0.2118  (10th pct of correct-prediction conf)
    #   top1_conf_wrong_p90   = 0.6465  (90th pct of wrong-prediction conf)
    #   random_baseline       = 0.0179  (1/56 classes)
    # Defensible operating window is [correct_p10, wrong_p90] = [0.21, 0.65].
    # Locked at correct_p10 → fires UNKNOWN on the bottom 10% of correct
    # predictions (predictable false-positive rate). Above this, 90% of
    # correct predictions live → trustworthy regime; below, signal is too
    # thin to commit. Unlike DDX (where confidences saturate near 1.0 and
    # required hand-picking at 10× random), MIMIC's distribution is well-
    # spread, so this is data-derived not anchored.
    UNKNOWN_THRESHOLD: float = 0.21


class _LLM:
    """LLM provider toggle, dispatcher toggle, and env-loaded secrets.

    Provider call defaults (model name, temperature, max_tokens) live next
    to the API wrappers in `src/llm/providers.py` — single consumer, fixed
    values, no need for config-level indirection.
    """

    PROVIDER: str       = "openai"              # "openai" | "anthropic"

    OPENAI_API_KEY: str      = os.getenv("OPENAI_API_KEY", "")
    ANTHROPIC_API_KEY: str   = os.getenv("ANTHROPIC_API_KEY", "")


class _PubMed:
    """NCBI Entrez / PubMed retrieval settings used by the reasoning LLM."""

    EMAIL: str     = os.getenv("ENTREZ_EMAIL", "")
    API_KEY: str   = os.getenv("ENTREZ_API_KEY", "")


class CFG:
    """Unified config accessor.

    Examples
    --------
    >>> from config import CFG
    >>> CFG.DDX.UNKNOWN_THRESHOLD
    0.15
    >>> CFG.PATHS.ARTIFACTS
    PosixPath('.../data/artifacts')
    >>> CFG.PATHS.DDX_TABLES
    PosixPath('.../outputs/ddx/tables')
    """

    PATHS   = _Paths()
    DDX     = _DDX()
    MIMIC   = _MIMIC()
    LLM     = _LLM()
    PUBMED  = _PubMed()
