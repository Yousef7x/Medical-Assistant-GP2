"""
src.llm.gpt4o_oneshot_extractor
===============================
Single-shot DDX evidence extractor — GPT-4o reads the full evidence schema
(208 binary + 6 numeric + 698 categorical / multi value rows = 912 features)
and returns the complete typed evidence dict in one response.

Kept as a calibration baseline. The production extractor is
``src.llm.embedder_gpt4o_mini_extractor`` (retrieval shortlist + per-evidence
verifier). The head-to-head comparison lives in
``src/ddx/Improvements_experiments/bge_vs_biolord_vs_gpt-oneshot_40cases.ipynb``
and notebook 01 section 8.

Public surface (matches the production extractor):
  extract_evidence_from_transcript(transcript, feature_encoder, ...)
  extract_evidence_from_audio(audio_path, feature_encoder, ...)
  build_extraction_artifact(...)
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from src.ddx.feature_encoder import DDXFeatureEncoder
from src.llm.providers import build_client, call_llm
from src.llm.whisper import transcribe_audio

logger = logging.getLogger(__name__)


# -----------------------------------------------------------------------------
# Prompts (single-shot whole-schema, v1 baseline)
# -----------------------------------------------------------------------------

EXTRACTION_SYSTEM = """
You are a clinical evidence extraction assistant.

Your task:
- Read the provided medical transcript or clinical summary.
- For each evidence item listed below, determine whether it is present or inferable.
- Output ONLY a valid JSON object mapping evidence codes to their values.
- Follow the exact format specified for each evidence type (binary / scale / categorical / multi-select).
- Use values only from the allowed value sets. Do not invent new value codes.
- Include ONLY evidences that are present or strongly implied. Omit the rest.
- Do NOT hallucinate symptoms that are not in the transcript.
- Do NOT include any text, markdown, or explanation outside the JSON object.
""".strip()

EXTRACTION_USER_TEMPLATE = """\
TRANSCRIPT:
{transcript}

EVIDENCE SCHEMA (include only evidences that are present or clearly implied):
{schema_block}

Return ONLY a valid JSON object with evidence codes as keys.
Use the exact format shown for each evidence type.
Omit evidences that are absent, unknown, or not mentioned.
"""


# -----------------------------------------------------------------------------
# Stage 1 — transcript -> evidence dict + feature vector
# -----------------------------------------------------------------------------

def extract_evidence_from_transcript(
    transcript: str,
    feature_encoder: DDXFeatureEncoder,
    llm_client: Any | None = None,
) -> tuple[dict, np.ndarray, dict]:
    """Extract typed evidence from a transcript with one GPT-4o call.

    Returns
    -------
    (ev_dict, feature_vector, meta)
        meta = {prompt_name, provider, model, latency_s, raw, n_features_set, ...}
    """
    if not transcript or not transcript.strip():
        logger.warning("Empty transcript — returning all-zero evidence vector.")
        zero = np.zeros(feature_encoder.n_features, dtype=np.float32)
        return {}, zero, {"stage": "extraction", "skipped": "empty transcript"}

    client = llm_client or build_client()
    user_msg = EXTRACTION_USER_TEMPLATE.format(
        transcript=transcript,
        schema_block=feature_encoder.build_prompt_schema(),
    )
    text, _, call_meta = call_llm(client, EXTRACTION_SYSTEM, user_msg)
    ev_dict = _parse_typed_response(text)

    feature_vector, breakdown = feature_encoder.encode_from_llm_output(ev_dict)

    meta = {
        "stage": "extraction",
        "prompt_name": "EXTRACTION_USER_TEMPLATE",
        **call_meta,
        "n_codes_returned":         len(ev_dict),
        "n_evidence_features_set":  int((feature_vector != 0).sum()),
        "n_skipped_tokens": len(breakdown.skipped_tokens),
        "raw_text": text[:1000],
    }
    return ev_dict, feature_vector, meta


# -----------------------------------------------------------------------------
# Full speech path: audio -> transcript -> evidence -> vector
# -----------------------------------------------------------------------------

def extract_evidence_from_audio(
    audio_path: str | Path,
    feature_encoder: DDXFeatureEncoder,
    llm_client: Any | None = None,
    whisper_model: str | None = None,
) -> tuple[str, dict, np.ndarray, dict]:
    """Whisper transcribe + v1 evidence extraction in one call.

    Returns
    -------
    (transcript, ev_dict, feature_vector, meta)
        meta = {whisper: {...}, extraction: {...}}
    """
    transcript, w_meta = transcribe_audio(audio_path, model_name=whisper_model)
    ev_dict, vec, x_meta = extract_evidence_from_transcript(
        transcript, feature_encoder, llm_client
    )
    return transcript, ev_dict, vec, {"whisper": w_meta, "extraction": x_meta}


# -----------------------------------------------------------------------------
# Session artifact builder (v1 shape — no `extractor` field, kept for backwards compat)
# -----------------------------------------------------------------------------

def build_extraction_artifact(
    transcript: str,
    transcript_source: str,
    ev_dict: dict,
    feature_vector: np.ndarray,
    meta: dict | None = None,
) -> dict:
    """Build the speech-extraction stage JSON artifact for session logging.

    Session-level IDs (``doctor_id`` / ``patient_id`` / ``session_id``) live
    at the top of the developer log and are not repeated here.
    """
    return {
        "input_mode":              "speech",
        "transcript_source":       transcript_source,
        "transcript_text":         transcript,
        "evidence_dict":           ev_dict,
        "n_evidence_features_set": int((feature_vector != 0).sum()),
        "extractor":               "gpt4o_oneshot",
        "meta":                    meta or {},
    }


# -----------------------------------------------------------------------------
# Response parsing
# -----------------------------------------------------------------------------

def _parse_typed_response(raw: str) -> dict:
    """Parse typed LLM JSON response. Returns {} on parse failure."""
    try:
        text = raw.strip()
        if text.startswith("```"):
            lines = text.split("\n")
            inner = lines[1:-1] if lines[-1].strip().startswith("```") else lines[1:]
            text = "\n".join(inner)
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            logger.error("Extraction LLM returned non-dict JSON: %r", raw[:200])
            return {}
        return parsed
    except json.JSONDecodeError as exc:
        logger.error("Extraction LLM returned invalid JSON: %s | raw=%r", exc, raw[:300])
        return {}
