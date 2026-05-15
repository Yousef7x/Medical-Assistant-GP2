"""
src.llm
=======
All LLM-using code, organised by role. One file per role; everything for
that role (prompts, classes, helpers, parsing) lives inside its file.

Modules
-------
embedder_gpt4o_mini_extractor.py
    Production evidence extractor: BioLORD retrieval shortlist plus a
    parallel per-evidence ``gpt-4o-mini`` verifier with quote grounding.
    Imported directly by every runtime consumer.

gpt4o_oneshot_extractor.py
    Single-shot extractor: dumps the full evidence schema into one prompt
    and asks GPT-4o for the complete typed evidence dict in one response.
    Kept as the calibration baseline; not used at runtime.

reasoning.py
    Reasoning LLM with PubMed retrieval. Annotates doctor-selected
    candidates with ``support_strength``, ``reasoning``,
    ``contradicting_evidence``, ``suggested_tests``, ``pubmed_summary``, and
    a deterministic per-candidate citation list. Does not reorder or
    invent candidates.

providers.py
    OpenAI and Anthropic client builders + thin call wrappers that return
    ``(text, raw_response, meta)``. Default model name, temperature, and
    ``max_tokens`` live here as module-level constants.

whisper.py
    Local Whisper transcription helper. Optional pyannote diarization
    emits ``D:`` / ``P:`` line prefixes. Default Whisper model size lives
    in this module.
"""
