# External validation

Notebooks that exercise the locked production pipeline on datasets that
were never part of training. Method-comparison benchmarks live separately
under `src/ddx/Improvements_experiments/`.

## Notebooks

| File | Role |
|------|------|
| `01_whisper_external_val.ipynb` | Whisper transcription on real medical audio ([Fareez et al. 2022](https://www.nature.com/articles/s41597-022-01423-1)). Transcribes 30 random cases with diarization on and scores WER against the reference. |

## Latest run — `01_whisper_external_val.ipynb`

30 random cases (seed=42), `medium.en`.

| Metric | Value |
|--------|-------|
| mean WER (overall) | 14.1% |
| median WER (overall) | 14.1% |
| max WER (overall) | 22.0% |
| mean CER | 8.8% |
| mean latency / case | 85.3 s |
| total wall time | 43.5 min |
| diarization | pyannote.audio 3.3 fell back on all 30 cases; per-speaker WER not measured |

## Outputs

`outputs/external_validation/<dataset>/{tables,figures}/` — one subfolder
per dataset.

- `sim_med_interviews/tables/whisper_wer.csv` — per-case WER, CER, latency, diarized flag
- `sim_med_interviews/tables/whisper_summary.json` — aggregate stats
