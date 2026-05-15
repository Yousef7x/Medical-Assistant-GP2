# DDX Improvements — Extraction & Feature-Representation Experiments

Benchmark notebooks that lock the two main decisions on the DDX speech path:

1. **Extraction** — which transcript-to-evidence-dict approach to use.
2. **Feature representation** — which evidence-to-vector layout the DDX classifier consumes.

Each notebook benchmarks against the production pipeline in `src/ddx/` and `src/llm/`.

## Notebooks

| File | Role |
|------|------|
| `bge_vs_biolord_vs_gpt-oneshot_40cases.ipynb` | Pick the sentence encoder (bge-small vs BioLORD) for the retrieval-based evidence extractor, lock `sim_floor`, and compare the production extractor against the single-shot baseline on 40 random validation cases (seed=42). |
| `feature_representation.ipynb` | Compare feature representations (production binary 912-d vs dense pooled / TF-IDF) under noisy LLM-extracted inputs. Trains XGBoost on 50K stratified train cases, evaluates on 10K stratified gold-test + the 40 noisy cases from the extraction notebook. |

## Run order

1. `bge_vs_biolord_vs_gpt-oneshot_40cases` — locks encoder + `sim_floor`, runs the production-vs-baseline head-to-head, writes the noisy per-case JSON.
2. `feature_representation` — reads that JSON, trains six XGBoost representations on gold + noisy, picks the production feature representation.

`notebooks/01_ddx_experiment.ipynb` runs independently. Its section 8 produces a single-shot baseline measurement at N=40 from a different sample.

## Outputs

All under `outputs/benchmarks/tables/`:

| File | Producer | Content |
|------|----------|---------|
| `bge_vs_biolord_vs_gpt-oneshot_40cases__shootout_summary.csv` | §3 | encoder shootout at sim_floor=0.55 |
| `bge_vs_biolord_vs_gpt-oneshot_40cases__sim_floor_sweep.csv` | §4 | sim_floor sweep on the winning encoder |
| `bge_vs_biolord_vs_gpt-oneshot_40cases__headtohead_summary.csv` | §5 | production vs single-shot baseline |
| `bge_vs_biolord_vs_gpt-oneshot_40cases__decision.json` | §6 | locked encoder, sim_floor, cap, verifier model |
| `bge_vs_biolord_vs_gpt-oneshot_40cases__noisy_symptoms.json` | §6 | 40 per-case records consumed by `feature_representation` |
| `feature_representation__summary.csv` | §5 | per-representation comparison (gold + noisy top-1 / top-3 / macro-F1, drops) |
| `feature_representation__decision.json` | §6 | locked representation + per-representation metrics |

Encoder-output caches live in `data/artifacts/` (deterministic for fixed model weights; not LLM-answer caches):

| File | Encoder | Size |
|------|---------|------|
| `bge_vs_biolord_vs_gpt-oneshot_40cases__schema_emb_bge-small.npz` | bge-small | ~1.4 MB |
| `bge_vs_biolord_vs_gpt-oneshot_40cases__schema_emb_biolord.npz`   | BioLORD | ~2.8 MB |

## Locked decisions

### Extraction

| field | value |
|-------|-------|
| final_decision | `v2_retrieval_verifier` |
| encoder_winner | `biolord` (FremyCompany/BioLORD-2023) |
| sim_floor | 0.70 |
| top_k_per_chunk | 5 |
| shortlist_cap | 70 |
| verifier_model | `gpt-4o-mini` |
| n_cases | 40 |
| random_seed | 42 |

Head-to-head:

| method | precision | recall | F1 | latency (s) |
|--------|----------:|-------:|---:|------------:|
| single-shot GPT-4o whole-schema | 0.9885 | 0.9572 | 0.9686 | 31.23 |
| retrieval + per-evidence verifier | 0.9071 | 0.9509 | 0.9270 | 4.02 |

The retrieval-based extractor is 7.8× faster per case, runs on the cheaper `gpt-4o-mini` verifier, and is more robust on rare or sparse evidence patterns. Locked for production.

### Representation

| field | value |
|-------|-------|
| final_decision | `binary 915d` |
| encoders_for_dense (tested) | `BAAI/bge-base-en-v1.5`, `FremyCompany/BioLORD-2023` |
| n_train | 50,000 (stratified) |
| n_gold_test | 10,000 (stratified, disjoint from noisy) |
| n_noisy_test | 40 (from the extraction notebook) |

| representation | dim | noisy_top1 | drop_top1 | drop_macroF1 |
|----------------|----:|-----------:|----------:|-------------:|
| **binary 915d (winner)** | 915 | **0.975** | **0.022** | **0.044** |
| whole-text bge-base 771d | 771 | 0.900 | 0.093 | 0.186 |
| mean-pool bge-base 771d | 771 | 0.850 | 0.144 | 0.223 |
| whole-text BioLORD 771d | 771 | 0.275 | 0.704 | 0.790 |
| mean-pool BioLORD 771d | 771 | 0.900 | 0.095 | 0.176 |
| TF-IDF 2670d | 2670 | 0.825 | 0.169 | 0.235 |

Binary one-hot wins every dimension. The same encoder under different aggregation produces dramatically different robustness, so the encoder × aggregation interaction matters as much as the encoder choice.

## Notes

- Exploratory work uses subsets of DDXPlus (capped via `nrows`). Full-data load is reserved for `notebooks/02_ddx_pipeline.ipynb`.
- Helpers stay inside the notebooks. New permanent modules under `src/ddx/` or `src/llm/` only after an experiment is approved for promotion.
- Schema-embedding `.npz` files are deterministic encoder output and may be cached on disk. LLM responses are never cached.
