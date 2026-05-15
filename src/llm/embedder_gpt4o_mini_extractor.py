"""
src.llm.embedder_gpt4o_mini_extractor
=====================================
Production DDX evidence extractor — retrieval-shortlisted closed-vocabulary
verifier.

Pipeline
--------
1. Embed the evidence schema (one-time, cached on disk) — BioLORD-2023.
2. Chunk and embed the dialogue — speaker turn -> sentence -> length fallback.
3. Retrieve a shortlist — top-K cosine per chunk + ``sim_floor`` + global cap.
4. Per-evidence verifier (parallel) — ``gpt-4o-mini`` with a type-aware prompt and retry.
5. Quote check + closed-vocab post-filter — drop anything without literal dialogue support.

Public surface
--------------
extract_evidence_from_transcript(transcript, feature_encoder, ...)
extract_evidence_from_audio(audio_path, feature_encoder, ...)
build_extraction_artifact(...)

Locked configuration
--------------------
Encoder       FremyCompany/BioLORD-2023
sim_floor     0.70
top_k/chunk   5
shortlist cap 70
verifier      gpt-4o-mini
parallelism   10 workers (ThreadPoolExecutor)
"""
from __future__ import annotations

import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import openai
from rapidfuzz import fuzz

from config import CFG
from src.ddx.feature_encoder import DDXFeatureEncoder
from src.llm.providers import build_client, call_openai
from src.llm.whisper import transcribe_audio

logger = logging.getLogger(__name__)


# =============================================================================
# Locked configuration
# =============================================================================

ENCODER_NAME     = "FremyCompany/BioLORD-2023"
SIM_FLOOR        = 0.70
TOP_K_PER_CHUNK  = 5
SHORTLIST_CAP    = 70
VERIFIER_MODEL   = "gpt-4o-mini"
DEFAULT_PARALLEL = 10
MAX_RETRIES      = 3
QUOTE_FUZZ_FLOOR = 95   # rapidfuzz partial_ratio fallback


# =============================================================================
# Module-level lazy state
# Loaded on first call; encoder + schema embeddings are heavy, so we keep them
# in memory after the first hit.
# =============================================================================

_encoder = None
_schema_emb: np.ndarray | None = None
_schema_rows: list[tuple[str, str | None, str, str]] | None = None
_evidence_meta: dict | None = None


def _evidence_meta_path() -> Path:
    return CFG.PATHS.DDXPLUS / "release_evidences.json"


def _schema_cache_path() -> Path:
    """Runtime schema-embedding cache. Lives in ARTIFACTS alongside the trained
    model bundle — it's deterministic per (encoder, schema) and part of the
    production runtime state, not a benchmark table."""
    short = ENCODER_NAME.split("/")[-1].replace(".", "_")
    return CFG.PATHS.ARTIFACTS / f"embedder_extractor_schema_emb_{short}.npz"


def _ensure_loaded() -> None:
    """Load encoder + schema embeddings + evidence meta on first call.

    Subsequent calls are no-ops. Schema embeddings are cached to disk so the
    sentence-transformer encode pass only happens once per project.
    """
    global _encoder, _schema_emb, _schema_rows, _evidence_meta

    if _evidence_meta is None:
        _evidence_meta = json.loads(_evidence_meta_path().read_text())
        logger.info("loaded evidence meta: %d codes", len(_evidence_meta))

    if _schema_rows is None:
        _schema_rows = _build_schema_search_rows(_evidence_meta)
        logger.info("built schema search rows: %d", len(_schema_rows))

    if _encoder is None:
        from sentence_transformers import SentenceTransformer
        _encoder = SentenceTransformer(ENCODER_NAME)
        logger.info("loaded sentence encoder: %s", ENCODER_NAME)

    if _schema_emb is None:
        cache = _schema_cache_path()
        if cache.exists():
            data = np.load(cache, allow_pickle=False)
            if int(data["n_rows"]) == len(_schema_rows):
                _schema_emb = data["vectors"]
                logger.info("loaded cached schema emb: %s", _schema_emb.shape)
                return
            logger.info(
                "schema cache stale (%d vs %d rows) — re-encoding",
                int(data["n_rows"]), len(_schema_rows),
            )
        texts = [r[2] for r in _schema_rows]
        _schema_emb = _encoder.encode(
            texts, normalize_embeddings=True,
            batch_size=64, show_progress_bar=False,
        ).astype(np.float32)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, vectors=_schema_emb, n_rows=np.array(len(_schema_rows)))
        logger.info("wrote schema emb cache -> %s", cache)


def _build_schema_search_rows(
    evidence_meta: dict,
) -> list[tuple[str, str | None, str, str]]:
    """Build (ev_id, value, search_text, dtype) rows for retrieval.

    Binary / numeric: one row per code (the question text).
    Categorical / Multi: one row for the question + one row per value-label.
    """
    rows: list[tuple[str, str | None, str, str]] = []
    for ev_id, meta in evidence_meta.items():
        q  = meta["question_en"]
        dt = meta["data_type"]
        if dt == "B":
            rows.append((ev_id, None, q, "B"))
        elif dt == "C":
            pv = meta.get("possible-values") or []
            is_numeric = bool(pv) and all(isinstance(v, (int, float)) for v in pv)
            if is_numeric:
                rows.append((ev_id, None, q, "C-num"))
            else:
                vm = meta.get("value_meaning", {}) or {}
                rows.append((ev_id, None, q, "C"))
                for v in pv:
                    val_key = str(v)
                    entry = vm.get(val_key, {})
                    label = (
                        entry.get("en", val_key) if isinstance(entry, dict)
                        else str(entry or val_key)
                    )
                    rows.append((ev_id, val_key, f"{q} - {label}", "C"))
        elif dt == "M":
            vm = meta.get("value_meaning", {}) or {}
            pv = meta.get("possible-values") or list(vm.keys())
            rows.append((ev_id, None, q, "M"))
            for v in pv:
                val_key = str(v)
                entry = vm.get(val_key, {})
                label = (
                    entry.get("en", val_key) if isinstance(entry, dict)
                    else str(entry or val_key)
                )
                rows.append((ev_id, val_key, f"{q} - {label}", "M"))
    return rows


# =============================================================================
# Stage 1 — chunk dialogue
# =============================================================================

# Speaker turn boundaries. We split on any "<Label>:" at the start of a line so
# the chunker handles whatever role names the source transcript uses — without
# the extractor having to know any specific dataset's vocabulary. Anything that
# isn't the lead doctor (see _DOCTOR_TOKENS) is routed to the 'P' channel; the
# verifier prompt admits patient confirmation, third-party reports, and
# doctor-stated findings all as positive evidence, so the only consequential
# asymmetry the speaker tag drives is "doctor questions don't count", which we
# want firing only for the lead clinician.
_SPEAKER_SPLIT = re.compile(
    r"(?:^|\n)\s*([A-Za-z][A-Za-z_\-]*)\s*:\s*",
    re.IGNORECASE,
)
_SENT_SPLIT     = re.compile(r"(?<=[.!?])\s+")
_SUBPART_SPLIT  = re.compile(r"[,;]\s+")


# Tokens treated as the lead clinician driving the visit. Anything else is 'P'.
_DOCTOR_TOKENS = {"doctor", "d", "dr", "physician"}


def _normalize_speaker(raw: str) -> str:
    """Map any captured speaker label to 'D' (lead doctor) or 'P' (everyone else).

    Rule: 'doctor'/'d'/'dr'/'physician' (case-insensitive) -> 'D'. Everyone
    else — patient, family, caregiver, nurse, visiting clinician, EMT, etc. —
    rides on 'P'. The verifier admits all of patient confirmation, family
    report, and doctor-stated findings as positive evidence, so the only
    asymmetry the speaker tag drives is the "doctor QUESTIONS alone don't
    count" rule, which we want firing only for the lead clinician.
    """
    return "D" if raw.strip().lower() in _DOCTOR_TOKENS else "P"


def _chunk_dialogue(dialogue: str) -> list[tuple[str, str]]:
    """Hybrid speaker-turn -> sentence -> length-fallback split.

    Returns a list of (speaker, chunk_text). Speaker is 'D', 'P', or '?'
    when no speaker labels are present (e.g. a raw transcript without
    Doctor:/Patient: prefixes).
    """
    chunks: list[tuple[str, str]] = []
    parts = _SPEAKER_SPLIT.split(dialogue)
    if len(parts) < 3:
        # No speaker labels — fall back to plain sentence split.
        for s in _SENT_SPLIT.split(dialogue):
            s = s.strip()
            if s and len(s) >= 3:
                chunks.append(("?", s))
        return chunks

    for i in range(1, len(parts), 2):
        speaker = _normalize_speaker(parts[i])
        turn    = parts[i + 1].strip() if i + 1 < len(parts) else ""
        if not turn:
            continue
        for s in _SENT_SPLIT.split(turn):
            s = s.strip()
            if not s or len(s) < 3:
                continue
            if len(s.split()) > 30:
                # Long sentence — split further on commas / semicolons.
                for sub in _SUBPART_SPLIT.split(s):
                    sub = sub.strip()
                    if sub and len(sub) >= 3:
                        chunks.append((speaker, sub))
            else:
                chunks.append((speaker, s))
    return chunks


# =============================================================================
# Stage 2 — retrieval shortlist
# =============================================================================

def _retrieve_shortlist(
    chunk_emb: np.ndarray,
    top_k: int = TOP_K_PER_CHUNK,
    sim_floor: float = SIM_FLOOR,
    cap: int = SHORTLIST_CAP,
    *,
    schema_emb: np.ndarray | None = None,
    schema_rows: list | None = None,
) -> dict[str, dict]:
    """Cosine top-K per chunk above sim_floor; union and cap.

    By default reads the module-level singletons (`_schema_emb`, `_schema_rows`)
    populated by ``_ensure_loaded()`` — that's the production path.
    Calibration-style notebooks that compare two encoders pass their own
    ``schema_emb`` and ``schema_rows`` so the same retrieval logic runs against
    each encoder's embeddings without touching module state.

    Returns dict ev_id -> {best_sim, best_chunk, values: set[str]}.
    """
    emb  = schema_emb  if schema_emb  is not None else _schema_emb
    rows = schema_rows if schema_rows is not None else _schema_rows
    if emb is None or rows is None or len(chunk_emb) == 0:
        return {}
    sims = chunk_emb @ emb.T   # (n_chunks, n_schema_rows)
    candidates: dict[str, dict] = {}

    for chunk_idx, sim_row in enumerate(sims):
        order = np.argsort(-sim_row)[:top_k]
        for sch_idx in order:
            sim = float(sim_row[sch_idx])
            if sim < sim_floor:
                break
            ev_id, value, _, _ = rows[sch_idx]
            slot = candidates.get(ev_id)
            if slot is None:
                candidates[ev_id] = {
                    "best_sim":   sim,
                    "best_chunk": int(chunk_idx),
                    "values":     set(),
                }
            elif sim > slot["best_sim"]:
                slot["best_sim"]   = sim
                slot["best_chunk"] = int(chunk_idx)
            if value is not None:
                candidates[ev_id]["values"].add(value)

    if len(candidates) > cap:
        ranked = sorted(candidates.items(), key=lambda kv: -kv[1]["best_sim"])
        candidates = dict(ranked[:cap])
    return candidates


# =============================================================================
# Stage 3 — per-evidence verifier (with prompt tweaks)
# =============================================================================

VERIFIER_SYSTEM = (
    "You are a clinical evidence verifier. For ONE evidence question at a time, "
    "decide whether the evidence is supported by the dialogue.\n\n"
    "What counts as PRESENT:\n"
    "- The patient confirms it directly or via clear paraphrase.\n"
    "- A third party speaking on the patient's behalf (e.g. caregiver) reports it.\n"
    "- The doctor STATES it as a finding, exam result, test result, observation, "
    "or diagnosis. Such statements are clinical findings, not questions, and "
    "count as positive evidence for the question being asked about.\n\n"
    "What counts as ABSENT:\n"
    "- The evidence is explicitly denied.\n"
    "- Only a doctor QUESTION is present with no supporting confirmation, "
    "report, or finding.\n\n"
    "What counts as UNCLEAR:\n"
    "- Neither present nor absent above; ambiguous mention.\n\n"
    "Output rules:\n"
    '- The "quote" MUST be a literal substring of the dialogue (or empty if '
    "absent/unclear).\n"
    "- Reply ONLY in JSON. Do not infer beyond what is supported."
)


def _build_user_binary(dialogue: str, q: str) -> str:
    return (
        f"DIALOGUE:\n{dialogue}\n\n"
        f"EVIDENCE QUESTION: {q}\n\n"
        'Reply JSON only: {"verdict": "present|absent|unclear", '
        '"quote": "<literal span or empty>"}'
    )


def _build_user_categorical(
    dialogue: str, q: str, options: list[tuple[str, str]]
) -> str:
    """Categorical verifier prompt. Prefers the closest-matching value over
    ``absent`` whenever any positive mention is present in the dialogue.
    """
    opt_str = "\n".join(f"  {v} = {l}" for v, l in options)
    return (
        f"DIALOGUE:\n{dialogue}\n\n"
        f"EVIDENCE QUESTION: {q}\n\n"
        f"OPTIONS:\n{opt_str}\n\n"
        "INSTRUCTIONS:\n"
        "- A value is mentioned if anyone in the dialogue states it: the "
        "patient directly, a third party reporting on the patient's behalf, "
        "or the doctor stating it as a finding or observation.\n"
        "- If ANY value listed is mentioned (directly or via paraphrase), "
        "pick the closest matching one.\n"
        '- Only return "absent" on explicit denial OR no mention at all.\n'
        '- Prefer picking the closest match over "absent" when there is any positive '
        "mention.\n\n"
        'Reply JSON only: {"value": "<V_x or absent>", '
        '"quote": "<literal span or empty>"}'
    )


def _build_user_numeric(dialogue: str, q: str, max_val: int) -> str:
    """Numeric-scale verifier prompt. Accepts explicit integers and
    qualitative descriptions (``mild`` / ``moderate`` / ``severe`` / etc.)
    and maps them onto the ``0..max_val`` scale.
    """
    return (
        f"DIALOGUE:\n{dialogue}\n\n"
        f"EVIDENCE QUESTION: {q}\n\n"
        f"This is a 0-to-{max_val} numeric scale.\n\n"
        "INSTRUCTIONS:\n"
        f"- If the patient (or doctor reporting on the patient) gives an "
        f"explicit number, return it as an integer 0-{max_val}.\n"
        "- If the symptom is described QUALITATIVELY (e.g. 'mild', 'moderate', "
        "'severe', 'intense', 'unbearable') without a number, estimate the "
        f"closest integer on the 0-{max_val} scale. Rough mapping: "
        f"none/denied → 0, mild → low quartile, moderate → middle, "
        f"severe → high quartile, unbearable/extreme → {max_val}.\n"
        '- Only return "absent" if the symptom is not mentioned at all '
        "(or is explicitly denied with no severity given).\n\n"
        'Reply JSON only: {"value": <integer> or "absent", '
        '"quote": "<literal span or empty>"}'
    )


def _build_user_multi(
    dialogue: str, q: str, options: list[tuple[str, str]]
) -> str:
    """Multi-select verifier prompt. Returns only values that are
    explicitly mentioned in the dialogue; no inference of related items.
    """
    opt_str = "\n".join(f"  {v} = {l}" for v, l in options)
    return (
        f"DIALOGUE:\n{dialogue}\n\n"
        f"EVIDENCE QUESTION: {q}\n\n"
        f"OPTIONS:\n{opt_str}\n\n"
        "INSTRUCTIONS:\n"
        "- Return ONLY values EXPLICITLY mentioned in the dialogue — by the "
        "patient, by a third party reporting on the patient's behalf, or "
        "stated by the doctor as a finding or observation.\n"
        "- Do NOT include related, similar, or implied values.\n"
        "- The quote field must contain the literal text supporting the values.\n"
        "- If unsure whether a value applies, leave it out.\n"
        "- An empty list is the right answer when nothing is explicitly confirmed.\n\n"
        'Reply JSON only: {"values": ["V_x", ...], '
        '"quote": "<literal span or empty>"}'
    )


def _value_options(meta: dict) -> list[tuple[str, str]]:
    """Build [(V_code, en_label), ...] for a C / M evidence."""
    pv = meta.get("possible-values") or list((meta.get("value_meaning") or {}).keys())
    vm = meta.get("value_meaning", {}) or {}
    out: list[tuple[str, str]] = []
    for v in pv:
        val_key = str(v)
        entry   = vm.get(val_key, {})
        label = (
            entry.get("en", val_key) if isinstance(entry, dict)
            else str(entry or val_key)
        )
        out.append((val_key, label))
    return out


def _parse_json_response(text: str) -> dict | None:
    """Tolerant JSON parser — strips ``` fences if present. Returns None on failure."""
    t = text.strip()
    if t.startswith("```"):
        lines = t.split("\n")
        t = "\n".join(lines[1:-1] if lines[-1].strip().startswith("```") else lines[1:])
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        return None


def _verify_one(
    dialogue: str,
    ev_id: str,
    llm_client: Any,
    model: str = VERIFIER_MODEL,
) -> dict:
    """One verifier call with exponential back-off on transient API errors.

    Returns {parsed, raw, dtype, meta} where meta carries token usage / latency.
    """
    if _evidence_meta is None:
        return {"parsed": None, "raw": "", "dtype": None, "meta": {"error": "meta not loaded"}}
    meta_e = _evidence_meta[ev_id]
    dt     = meta_e["data_type"]
    q      = meta_e["question_en"]

    if dt == "B":
        user = _build_user_binary(dialogue, q)
    elif dt == "C":
        pv = meta_e.get("possible-values") or []
        is_numeric = bool(pv) and all(isinstance(v, (int, float)) for v in pv)
        if is_numeric:
            user = _build_user_numeric(dialogue, q, int(max(pv)))
        else:
            user = _build_user_categorical(dialogue, q, _value_options(meta_e))
    elif dt == "M":
        user = _build_user_multi(dialogue, q, _value_options(meta_e))
    else:
        return {"parsed": None, "raw": "", "dtype": dt, "meta": {"skipped": dt}}

    last_err: Exception | None = None
    for attempt in range(MAX_RETRIES):
        try:
            text, _, m = call_openai(llm_client, VERIFIER_SYSTEM, user, model=model)
            return {
                "parsed":  _parse_json_response(text),
                "raw":     text[:400],
                "dtype":   dt,
                "meta":    m,
                "attempt": attempt + 1,
            }
        except (openai.RateLimitError, openai.APIError,
                openai.APIConnectionError, openai.APITimeoutError) as e:
            last_err = e
            time.sleep(2 ** attempt)
        except Exception as e:
            last_err = e
            break
    return {
        "parsed": None,
        "raw":    "",
        "dtype":  dt,
        "meta":   {"error": str(last_err)[:200] if last_err else "unknown"},
    }


def _verify_shortlist_parallel(
    dialogue: str,
    shortlist: dict[str, dict],
    llm_client: Any,
    max_workers: int = DEFAULT_PARALLEL,
    model: str = VERIFIER_MODEL,
) -> dict[str, dict]:
    """Run verifier calls for one extraction in parallel via ThreadPoolExecutor.

    OpenAI SDK is thread-safe; each call is I/O-bound so threads work fine.
    """
    results: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {
            ex.submit(_verify_one, dialogue, ev_id, llm_client, model): ev_id
            for ev_id in shortlist
        }
        for fut in as_completed(futures):
            ev_id = futures[fut]
            try:
                results[ev_id] = fut.result()
            except Exception as e:
                dt = (
                    _evidence_meta[ev_id]["data_type"]
                    if _evidence_meta and ev_id in _evidence_meta
                    else None
                )
                results[ev_id] = {
                    "parsed": None, "raw": "", "dtype": dt,
                    "meta":   {"error": str(e)[:200]},
                }
    return results


# =============================================================================
# Stage 4 — quote check + closed-vocab post-filter
# =============================================================================

_WS = re.compile(r"\s+")


def _quote_in_dialogue(quote: str, dialogue: str) -> bool:
    """Whitespace+case-normalized literal substring check, with rapidfuzz fallback."""
    if not quote or not isinstance(quote, str):
        return False
    norm_q = _WS.sub(" ", quote.strip().lower())
    norm_d = _WS.sub(" ", dialogue.lower())
    if not norm_q:
        return False
    if norm_q in norm_d:
        return True
    return fuzz.partial_ratio(norm_q, norm_d) >= QUOTE_FUZZ_FLOOR


def _build_evidence_dict(
    dialogue: str, verifier_results: dict[str, dict]
) -> tuple[dict, list[tuple[str, str]]]:
    """Apply quote check + closed-vocab post-filter.

    Returns `(typed_evidence_dict, drops)` where drops is `[(ev_id, reason), ...]`.
    The dict is shape-compatible with `DDXFeatureEncoder.encode_from_llm_output`.
    """
    out: dict = {}
    drops: list[tuple[str, str]] = []
    if _evidence_meta is None:
        return out, drops

    for ev_id, rec in verifier_results.items():
        parsed = rec.get("parsed")
        dtype  = rec.get("dtype")
        if not isinstance(parsed, dict):
            drops.append((ev_id, "no parsed JSON"))
            continue
        meta_e = _evidence_meta.get(ev_id)
        if meta_e is None:
            drops.append((ev_id, "unknown ev_id"))
            continue
        quote = parsed.get("quote", "") or ""

        if dtype == "B":
            verdict = (parsed.get("verdict") or "").lower()
            if verdict != "present":
                drops.append((ev_id, f"verdict={verdict or 'missing'}"))
                continue
            if not _quote_in_dialogue(quote, dialogue):
                drops.append((ev_id, "quote not in dialogue"))
                continue
            out[ev_id] = 1

        elif dtype == "C":
            value = parsed.get("value")
            pv    = meta_e.get("possible-values") or []
            is_numeric = bool(pv) and all(isinstance(v, (int, float)) for v in pv)
            if value is None or (
                isinstance(value, str)
                and value.lower() in ("absent", "none", "na", "")
            ):
                drops.append((ev_id, "absent/none value"))
                continue
            if not _quote_in_dialogue(quote, dialogue):
                drops.append((ev_id, "quote not in dialogue"))
                continue
            if is_numeric:
                try:
                    iv = int(value)
                except (TypeError, ValueError):
                    drops.append((ev_id, f"non-int value={value!r}"))
                    continue
                if iv < int(min(pv)) or iv > int(max(pv)):
                    drops.append((ev_id, f"out-of-range {iv}"))
                    continue
                out[ev_id] = iv
            else:
                pv_strs = [str(v) for v in pv]
                if str(value) not in pv_strs:
                    drops.append((ev_id, f"value not in pv: {value!r}"))
                    continue
                out[ev_id] = str(value)

        elif dtype == "M":
            values = parsed.get("values", [])
            if not isinstance(values, list) or not values:
                drops.append((ev_id, "empty values list"))
                continue
            pv_strs = set(str(v) for v in (
                meta_e.get("possible-values")
                or list((meta_e.get("value_meaning") or {}).keys())
            ))
            keep = [str(v) for v in values if str(v) in pv_strs]
            if not keep:
                drops.append((ev_id, f"no values in pv: {values}"))
                continue
            if not _quote_in_dialogue(quote, dialogue):
                drops.append((ev_id, "quote not in dialogue"))
                continue
            out[ev_id] = keep

    return out, drops


# =============================================================================
# Public API
# =============================================================================

def extract_evidence_from_transcript(
    transcript: str,
    feature_encoder: DDXFeatureEncoder,
    llm_client: Any | None = None,
    max_workers: int = DEFAULT_PARALLEL,
    verifier_model: str = VERIFIER_MODEL,
) -> tuple[dict, np.ndarray, dict]:
    """Run the full evidence-extraction pipeline on a transcript.

    Parameters
    ----------
    transcript      raw transcript text (or DDXPlus-style dialogue)
    feature_encoder loaded DDXFeatureEncoder (matches the trained model)
    llm_client      OpenAI client; built lazily from CFG if None
    max_workers     concurrent verifier calls (default 10)
    verifier_model  override for testing alternate models

    Returns
    -------
    (ev_dict, feature_vector, meta) where meta carries pipeline + token stats.
    """
    if not transcript or not transcript.strip():
        logger.warning("empty transcript -> all-zero vector")
        zero = np.zeros(feature_encoder.n_features, dtype=np.float32)
        return {}, zero, {"stage": "extraction", "skipped": "empty transcript"}

    _ensure_loaded()
    if llm_client is None:
        llm_client = build_client("openai")

    t0 = time.time()

    # Stage 1 — chunk dialogue and embed each chunk.
    chunks = _chunk_dialogue(transcript)
    if not chunks:
        logger.warning("no chunks after splitting -> all-zero vector")
        zero = np.zeros(feature_encoder.n_features, dtype=np.float32)
        return {}, zero, {"stage": "extraction", "skipped": "no chunks"}

    chunk_texts = [t for _, t in chunks]
    chunk_emb = _encoder.encode(
        chunk_texts, normalize_embeddings=True,
        batch_size=64, show_progress_bar=False,
    ).astype(np.float32)
    logger.info("stage 1: %d chunks embedded -> %s", len(chunks), chunk_emb.shape)

    # Stage 2 — cosine retrieval shortlist.
    shortlist = _retrieve_shortlist(chunk_emb)
    logger.info("stage 2: shortlist size = %d", len(shortlist))

    # Stage 3 — per-evidence verifier (parallel).
    verifier_results = _verify_shortlist_parallel(
        transcript, shortlist, llm_client, max_workers, verifier_model
    )
    logger.info("stage 3: %d verifier results", len(verifier_results))

    # Stage 4 — quote check + closed-vocab post-filter.
    ev_dict, drops = _build_evidence_dict(transcript, verifier_results)
    logger.info(
        "stage 4: %d kept, %d dropped", len(ev_dict), len(drops),
    )

    # Encode the kept evidences into a feature vector.
    feature_vector, _ = feature_encoder.encode_from_llm_output(ev_dict)

    # Aggregate token usage / latency from the parallel verifier calls.
    total_pt, total_ct, n_errors = _aggregate_call_stats(verifier_results)

    meta = {
        "stage":                  "extraction",
        "method":                 "embedder_gpt4o_mini",
        "encoder":                ENCODER_NAME,
        "sim_floor":              SIM_FLOOR,
        "top_k":                  TOP_K_PER_CHUNK,
        "cap":                    SHORTLIST_CAP,
        "verifier_model":         verifier_model,
        "max_workers":            max_workers,
        "n_chunks":               len(chunks),
        "shortlist_size":         len(shortlist),
        "n_verifier_calls":       len(verifier_results),
        "n_verifier_errors":      n_errors,
        "n_codes_returned":         len(ev_dict),
        "n_evidence_features_set":  int((feature_vector != 0).sum()),
        "n_drops":                len(drops),
        "drops_sample":           drops[:20],
        "total_prompt_tokens":    total_pt,
        "total_completion_tokens": total_ct,
        "latency_s":              round(time.time() - t0, 3),
    }
    return ev_dict, feature_vector, meta


def extract_evidence_from_audio(
    audio_path: str | Path,
    feature_encoder: DDXFeatureEncoder,
    llm_client: Any | None = None,
    max_workers: int = DEFAULT_PARALLEL,
    verifier_model: str = VERIFIER_MODEL,
    whisper_model: str | None = None,
) -> tuple[str, dict, np.ndarray, dict]:
    """Full speech path: audio -> Whisper transcript -> evidence vector."""
    # Diarize so the verifier prompt's "doctor question alone is not positive
    # evidence" rule can fire on real audio. Falls back to plain Whisper
    # output if pyannote isn't installed or HUGGINGFACE_TOKEN is missing.
    transcript, w_meta = transcribe_audio(
        audio_path, model_name=whisper_model, diarize=True
    )
    ev_dict, vec, x_meta = extract_evidence_from_transcript(
        transcript, feature_encoder, llm_client, max_workers, verifier_model
    )
    return transcript, ev_dict, vec, {"whisper": w_meta, "extraction": x_meta}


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
        "extractor":               "embedder_gpt4o_mini",
        "meta":                    meta or {},
    }


# =============================================================================
# Internal: meta aggregation
# =============================================================================

def _aggregate_call_stats(verifier_results: dict[str, dict]) -> tuple[int, int, int]:
    """Sum prompt tokens / completion tokens / verifier errors across all results."""
    total_pt = 0
    total_ct = 0
    n_errors = 0
    for r in verifier_results.values():
        m = r.get("meta") or {}
        total_pt += m.get("prompt_tokens", 0) or 0
        total_ct += m.get("completion_tokens", 0) or 0
        if "error" in m:
            n_errors += 1
    return total_pt, total_ct, n_errors
