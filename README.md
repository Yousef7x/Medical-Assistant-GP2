# Medical AI Assistant

A clinician-in-the-loop diagnostic support system.

**The system recommends. The doctor decides.**

---

## System overview

| Path      | Input                                | Component                          | Output                              |
|-----------|--------------------------------------|------------------------------------|-------------------------------------|
| Speech    | Audio → Whisper → transcript         | Evidence extractor + DDX classifier | Top-3 diagnoses + UNKNOWN          |
| Lab       | Patient-keyed lab values             | Lab classifier                     | Top-3 diagnoses + UNKNOWN           |
| Reasoning | Doctor-selected candidates           | Reasoning LLM + PubMed             | Per-candidate evidence annotations  |

The two paths surface their Top-3 independently. The doctor selects from the
two side-by-side panels and may add manual entries. The reasoning LLM
annotates each selected candidate with supporting and contradicting evidence,
suggested next tests, and a literature summary; it does not reorder the list.
The doctor locks the final diagnosis.

The doctor-facing Gradio UI (`notebooks/06_end_to_end_demo.ipynb`) gates entry
behind a login, lets the doctor pick a linked patient, start a new session, or
load a previously locked session for review.

---

## Project structure

```
Medical-AI-Assistant/
├── config.py                            # Paths, runtime toggles, UNKNOWN thresholds
├── requirements.txt
├── .env.example
│
├── data/
│   ├── raw/                             # User-supplied datasets (gitignored)
│   ├── processed/                       # UI fixtures (ddx_demo.parquet, mimic_demo.parquet)
│   ├── artifacts/                       # Trained model bundles (gitignored)
│   └── app.db                           # SQLite — one row per locked demo session
│
├── notebooks/                           # See notebooks/README.md
│   ├── 01_ddx_experiment.ipynb          # subset benchmark of DDX classifier candidates
│   ├── 02_ddx_pipeline.ipynb            # full-data DDX training + artifact bundle
│   ├── 03_ui_incremental.ipynb          # speech-path development UI (outdated)
│   ├── 04_mimic_experiment.ipynb        # MIMIC lab-path benchmark + locked config
│   ├── 05_mimic_pipeline.ipynb          # full-data MIMIC training + artifact bundle
│   ├── 06_end_to_end_demo.ipynb         # doctor-facing Gradio UI
│   └── reasoning_llm_evaluation.ipynb   # reasoning LLM eval on hand-curated cases
│
├── src/
│   ├── ddx/
│   │   ├── feature_encoder.py           # type-aware DDXPlus evidence encoder
│   │   ├── pipeline.py                  # raw loaders, save/load, predict_top_k
│   │   ├── dialogue.py                  # DDXPlus dialogue wrapper
│   │   ├── ddxplus_dialogue.py          # vendored upstream converter
│   │   ├── external_eval/               # Whisper external validation
│   │   └── Improvements_experiments/    # extraction + feature-rep benchmarks
│   ├── llm/
│   │   ├── embedder_gpt4o_mini_extractor.py  # production evidence extractor
│   │   ├── gpt4o_oneshot_extractor.py   # single-shot extractor (baseline)
│   │   ├── whisper.py                   # Whisper transcription helper
│   │   ├── providers.py                 # OpenAI / Anthropic API wrappers
│   │   └── reasoning.py                 # reasoning LLM + PubMed retrieval
│   ├── mimic/
│   │   └── pipeline.py                  # raw loaders, features, save/load, inference
│   ├── utils/
│   │   └── logging_utils.py             # project-wide logging configuration
│   ├── db.py                            # SQLite layer for the demo UI
│   └── session_logger.py                # per-session developer log (JSON)
│
└── outputs/
    ├── ddx/{tables,figures,predictions}/        # DDX production tables
    ├── mimic/{tables,figures,predictions}/      # MIMIC lab-path outputs
    ├── benchmarks/{tables,figures}/             # method comparisons
    ├── external_validation/<dataset>/{tables,figures}/
    └── sessions/<session_id>/                   # developer logs + audio copy per session
```

---

## Setup

The canonical notebook runtime for this project is **Google Colab with Google
Drive mounted**. The active notebooks intentionally include `/content/drive`
and `google.colab` setup cells because the project, datasets, and demo
artifacts were built and validated in that environment. A local checkout is
still useful for reading the code, inspecting artifacts, and running helper
modules, but the notebooks are not presented as local-first notebooks without
minor setup adaptation.

```bash
git clone <repo-url>
cd Medical-AI-Assistant

python -m venv .venv
source .venv/bin/activate         # Windows: .venv\Scripts\activate

pip install -r requirements.txt

cp .env.example .env
# Edit .env and add OPENAI_API_KEY (and optional ANTHROPIC_API_KEY, ENTREZ_*).
```

Datasets live in a sibling folder of the project (`<project parent>/Medical
Assistant Datasets/...`) so `config.py` resolves the same dataset layout in the
Drive-backed Colab project and in a matching local checkout. See **Data
sources** below for download links and expected layout.

---

## Data sources

| Dataset                     | Source                                                                                      | Used by         |
|-----------------------------|---------------------------------------------------------------------------------------------|-----------------|
| DDXPlus                     | [github.com/mila-iqia/ddxplus](https://github.com/mila-iqia/ddxplus)                        | Speech path     |
| MIMIC-IV (HOSP module)      | [physionet.org/content/mimiciv](https://physionet.org/content/mimiciv/)                     | Lab path        |
| AHRQ HCUP DXCCSR mapping    | [hcup-us.ahrq.gov/toolssoftware/ccsr/dxccsr.jsp](https://hcup-us.ahrq.gov/toolssoftware/ccsr/dxccsr.jsp) | ICD-10 → CCSR   |
| Fareez patient interviews   | [nature.com/articles/s41597-022-01423-1](https://www.nature.com/articles/s41597-022-01423-1) | Whisper external validation |

Expected on-disk layout under `<project-parent>/Medical Assistant Datasets/`:

```
DDXPlus Dataset/
    release_train_patients.csv
    release_validate_patients.csv
    release_test_patients.csv
    release_evidences.json
    release_conditions.json

MIMIC-IV/Subset For Medical Assitant/
    admissions.csv.gz
    patients.csv
    diagnoses_icd.csv.gz
    d_icd_diagnoses.csv.gz
    d_labitems.csv.gz
    labevents.csv

DXCCSR-v2026-1/DXCCSR_v2026-1.csv
```

Paths resolve via `CFG.PATHS.DDXPLUS`, `CFG.PATHS.MIMIC`, `CFG.PATHS.CCSR`.
MIMIC-IV requires PhysioNet credentialed access; MIMIC-derived artifacts are
not committed to this repository per PhysioNet's data-use agreement.

---

## Pipelines

The speech and lab paths each have a benchmark notebook that locks the
production configuration, and a pipeline notebook that trains on full data
and writes the artifact bundle the UI loads. The reasoning LLM is stateless
and runs at inference time only. See `notebooks/README.md` for the per-
notebook flow and saved-output map.

| Path  | Benchmark notebook            | Production notebook            | Artifact prefix              |
|-------|-------------------------------|--------------------------------|------------------------------|
| DDX   | `01_ddx_experiment.ipynb`     | `02_ddx_pipeline.ipynb`        | `data/artifacts/ddx_*`       |
| Lab   | `04_mimic_experiment.ipynb`   | `05_mimic_pipeline.ipynb`      | `data/artifacts/mimic_*`     |

**Production classifiers: XGBoost on both paths.**

### Headline metrics

| Path  | Top-1   | Top-3   | Macro F1 | Test set        |
|-------|---------|---------|----------|-----------------|
| DDX   | 0.9976  | 1.0000  | 0.9971   | 134K patients   |
| Lab   | 0.4077  | 0.6224  | 0.3150   | 17K admissions  |

---

## UNKNOWN thresholds

Both classifiers expose an UNKNOWN flag when their top-1 confidence falls
below a locked threshold. The flag surfaces in the UI as a warning; Top-3 is
still shown so the doctor has the option to proceed. UNKNOWN itself is never
a selectable diagnosis.

- **DDX** — `CFG.DDX.UNKNOWN_THRESHOLD = 0.15`. Hand-picked: well above the
  random baseline (1/49 ≈ 0.02), well below the ≥0.999 confidence the model
  assigns on gold inputs. DDX confidences cluster near 1.0, so a data-derived
  threshold would fire UNKNOWN on every real inference.
- **Lab** — `CFG.MIMIC.UNKNOWN_THRESHOLD = 0.21`. Data-derived from the test
  split: 90% of correct predictions sit above 0.21, so below this point
  signal is too thin to commit.

Thresholds are read directly inside `predict_top_k` — not runtime
parameters.

---

## Doctor demo — login, case, saved sessions

`notebooks/06_end_to_end_demo.ipynb` is the doctor-facing Gradio UI. Five
tabs, gated behind a login:

```
Login  →  Case  →  Diagnostic  →  Candidates  →  Reasoning & Lock
```

- **Login** — single demo credential pair. Other tabs hidden until sign-in succeeds.
- **Case** — patient dropdown, auto-pulled labs, list of previously locked sessions for review, and a *Start new session* button.
- **Diagnostic** — audio recorder/upload or canned transcript, runs the speech and lab classifiers.
- **Candidates** — speech Top-3, lab Top-3 with per-CCSR ICD drilldown, optional manual entry, *Run reasoning* button.
- **Reasoning & Lock** — annotated cards per candidate, doctor picks which to lock as final.

On lock, the system writes:
- a polished session summary row to `data/app.db` (read by the *Saved sessions* picker on the Case tab),
- the full developer log to `outputs/sessions/<session_id>/session_log.json`, plus the original audio copy when applicable.

The DB layer is intentionally minimal (one table, demo-only credentials). See
`src/db.py` for the schema and helpers.

---

## Whisper external validation

Whisper (`medium.en`) transcription scored against the
[Fareez simulated patient-physician interviews dataset](https://www.nature.com/articles/s41597-022-01423-1).
30 random cases, seed=42.

| Metric              | Value |
|---------------------|-------|
| mean WER (overall)  | 14.1% |
| median WER (overall)| 14.1% |
| max WER (overall)   | 22.0% |
| mean CER            |  8.8% |
| mean latency / case | 85.3 s |

Diarization (pyannote.audio 3.3) fell back on all 30 cases; overall WER is
the headline signal, per-speaker WER not measured.

Notebook: `src/ddx/external_eval/01_whisper_external_val.ipynb`.
Outputs: `outputs/external_validation/sim_med_interviews/tables/`.

---

## Guardrails

- LLMs never introduce diagnoses outside the doctor-selected candidate set.
- Reasoning LLM annotates candidates; it does not reorder or rank them.
- Doctor locks the final diagnosis — the system cannot override this.
- Every session writes a developer log for audit and refinement.
- UNKNOWN is a UI state, not a selectable diagnosis — Top-3 is still surfaced when UNKNOWN fires.
