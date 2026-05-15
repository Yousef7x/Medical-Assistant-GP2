# Notebooks

Top-level notebooks that train, evaluate, and demo the speech path, the lab
path, and the reasoning LLM. Production classifiers are XGBoost on both
paths.

## Files

| File | Role |
|------|------|
| `01_ddx_experiment.ipynb` | Subset-data exploration. Encoding sanity, three-classifier comparison (XGBoost / NN / SVM), and an end-to-end test of the evidence extractor. |
| `02_ddx_pipeline.ipynb`   | Full-data DDX training of the chosen classifier, evaluation on the held-out test split, and the saved artifact bundle. |
| `03_ui_incremental.ipynb` | Speech-path development UI (outdated). Two-tab Gradio app: doctor view + dev view with raw intermediate state. |
| `04_mimic_experiment.ipynb` | MIMIC sensitivity sweeps (lab presence floor, label frequency floor, time window, feature ablation, single vs multi-label, LR / RF / XGB). Locks the configuration in `final_decision.json`. |
| `05_mimic_pipeline.ipynb` | Full-data MIMIC training of the locked config with a 3×3 XGB tuning sweep on validation, refit on train+val, single-shot test eval. Writes the deployable artifact bundle. |
| `06_end_to_end_demo.ipynb` | Doctor-facing Gradio UI. Five tabs: Login → Case → Diagnostic → Candidates → Reasoning & Lock. Writes a polished session summary to `data/app.db` and a full developer log to `outputs/sessions/<session_id>/`. |
| `reasoning_llm_evaluation.ipynb` | Reasoning LLM eval on hand-curated cases (known truth + symptoms + labs). Measures whether annotations are clinically reasonable. |

## Run order

1. `01_ddx_experiment` — benchmark candidate classifiers on a subset, smoke-test the evidence extractor.
2. `02_ddx_pipeline` — train on full DDXPlus, write the artifact bundle to `data/artifacts/`.
3. `04_mimic_experiment` — sensitivity sweeps that lock preprocessing + classifier choice. Writes `outputs/mimic/tables/final_decision.json`.
4. `05_mimic_pipeline` — read the locked config, train on full MIMIC, write the artifact bundle. Must run after 04.
5. `06_end_to_end_demo` — doctor-facing Gradio UI on top of both artifact bundles.

## Outputs

| Notebook | Outputs |
|----------|---------|
| 01 | `outputs/benchmarks/tables/01_ddx_experiment__models__summary.csv` + per-class CSVs · `01_ddx_experiment__models__aggregate.json` |
| 02 | `data/artifacts/ddx_*` bundle · `outputs/ddx/tables/02_ddx_pipeline__training_summary.csv` |
| 03 | `outputs/sessions/<session_id>/session_log.json` per run |
| 04 | `outputs/mimic/tables/final_decision.json` · `experiment_results_notebook04.csv` · `04_label_floor_boundary_classes.csv` |
| 05 | `data/artifacts/mimic_*` bundle · `outputs/mimic/tables/05_mimic_pipeline__{tuning__sweep.csv, test__metrics.json, test__per_class.csv}` |
| 06 | `outputs/sessions/<session_id>/session_log.json` per started session (plus `audio.<ext>` when audio was supplied) · one row in `data/app.db::sessions` per locked session |

## Notes

- Dataset paths are configured in `config.py`: `CFG.PATHS.DDXPLUS`, `CFG.PATHS.MIMIC`, `CFG.PATHS.CCSR`. Loaders expect the datasets as siblings of the project root.
- The demo SQLite DB lives at `CFG.PATHS.DB` (`data/app.db`). The file and schema are created automatically on first import of `src.db`.
- 01 section 8 (the evidence-extractor experiment) makes live LLM calls. Sections 1-7 and notebook 02 do not.
- 06 is the doctor-facing demo. 03 is a development UI retained for inspection only.
