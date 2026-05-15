"""
src.ddx
=======
DDX speech-path package — data plumbing, evidence encoding, and runtime
inference helpers.

The evidence extractor used by every consumer lives in
``src.llm.embedder_gpt4o_mini_extractor``; a single-shot extractor is kept
in ``src.llm.gpt4o_oneshot_extractor`` as a calibration baseline.

Modules
-------
feature_encoder.py
    Type-aware encoder that builds the fixed evidence-vector schema from
    ``release_evidences.json``, encodes raw tokens or LLM-produced evidence
    dicts, and exposes statement helpers for debugging and dialogue rendering.

pipeline.py
    Raw DDXPlus loaders, demographic concat helpers, trained-artifact
    save/load, and the runtime ``predict_top_k`` used by the UI and benchmarks.

dialogue.py
    Wrapper around the vendored DDXPlus dialogue converter. Exposes
    ``row_to_dialogue(row)`` for benchmark code.

ddxplus_dialogue.py
    Vendored upstream DDXPlus conversion script. Not imported by notebooks —
    use ``dialogue.py`` instead.

Modelling, training, threshold tuning, and hyperparameter sweeps live in
the notebooks, not here.
"""
