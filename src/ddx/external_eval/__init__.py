"""
src.ddx.external_eval
=====================
External-dataset evaluation for the DDX speech path.

Notebooks in this folder exercise the locked production pipeline against
datasets the model was never trained on. Outputs land under
``outputs/external_validation/<dataset>/{tables,figures}/``.

Notebooks
---------
01_whisper_external_val.ipynb
    Smoke-test ``src.llm.whisper`` on real medical audio
    (Fareez et al. 2022). Transcribes with diarization on and scores WER
    against the reference.

When wiring a new dataset, add ``<dataset>.py`` next to this file with the
loader and any label-extraction step needed.
"""
