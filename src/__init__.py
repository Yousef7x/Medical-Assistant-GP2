"""
src
===
Source package root for the Medical AI Assistant project.

Subpackages
-----------
ddx
    DDX speech-path code: evidence encoder, raw DDXPlus loaders, runtime
    inference helpers, and the vendored DDXPlus dialogue converter.

llm
    All LLM-using code: evidence extractor, single-shot extractor baseline,
    reasoning LLM with PubMed retrieval, Whisper transcription helper, and
    OpenAI / Anthropic provider wrappers.

mimic
    MIMIC-IV lab-path code: raw loaders, feature pipeline, label-space
    derivation, runtime inference helpers.

utils
    Shared logging configuration.

Standalone modules
------------------
db.py
    SQLite layer for the demo UI: login, doctor-patient links, and one row
    per locked session with a polished session summary.

session_logger.py
    Per-session developer log. Writes one JSON file per session under
    ``outputs/sessions/<session_id>/`` capturing every pipeline stage.
"""
