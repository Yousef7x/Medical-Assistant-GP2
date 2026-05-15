"""
src.ddx.feature_encoder
=======================
Type-aware encoder for DDXPlus evidence vectors. Builds a flat feature
schema from ``release_evidences.json`` (B / C / M dtypes) and turns evidence
(raw tokens or LLM evidence dicts) into a fixed-length float32 vector for
the downstream classifier.

Public surface
--------------
DDXFeatureEncoder
    Build the schema once, encode many patients.
EncodingBreakdown
    Per-call audit (what was set, what was skipped).
tokens_to_statements(tokens)
    Raw EVIDENCES tokens -> readable clinical statements.
evidence_dict_to_statements(ev_dict)
    LLM evidence dict -> readable clinical statements.
statements_to_conversation_block(statements)
    Statements -> labelled text block.

Implementation notes
--------------------
- The schema is plain dicts; it serialises to one JSON file (no pickle).
- Three index lookup tables make per-token encoding O(1).
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Iterable

import numpy as np

logger = logging.getLogger(__name__)


# Recognised string spellings of "no" / "false" — used by ``_truthy`` so an
# LLM that returns the literal word ``"false"`` (instead of ``0`` or omitting
# the code) does not accidentally encode the binary feature as present.
_FALSY_STRINGS: frozenset[str] = frozenset({
    "", "0", "false", "no", "null", "none", "n", "f",
})


def _truthy(value) -> bool:
    """Decide whether an LLM-returned binary value means "present".

    The extractor prompts say to return ``1`` for present and to OMIT the
    code otherwise, so a "False"-meaning value should be rare. But because
    a misbehaving LLM may return strings like ``"false"`` (which are
    truthy in Python — ``bool("false") is True``), this helper checks the
    string form against ``_FALSY_STRINGS`` BEFORE the int-cast fallback.
    Without that check, ``"false"`` / ``"no"`` would silently set the
    binary feature to 1.0.
    """
    if isinstance(value, str) and value.strip().lower() in _FALSY_STRINGS:
        return False
    try:
        return int(value) != 0
    except (TypeError, ValueError):
        return bool(value)


# =============================================================================
# Encoding breakdown — per-call audit info
# =============================================================================

class EncodingBreakdown:
    """Audit info from one ``encode_*`` call. Returned alongside the vector.

    Fields:
      n_features            length of the encoded vector (912 today)
      set_features          [(feature_name, value, source), ...] — every
                            non-zero slot + the input token that wrote it
      skipped_tokens        [(token, reason), ...] — inputs we couldn't place.
                            Reasons: "unknown binary token", "unknown ev_id",
                            "no matching C/M value", "numeric parse failure"
      evidence_type_counts  per-type tally (binary / numeric / categorical / multi)
    """

    def __init__(self, n_features: int):
        self.n_features = n_features
        self.set_features: list[tuple[str, float, str]] = []
        self.skipped_tokens: list[tuple[str, str]] = []
        self.evidence_type_counts: dict[str, int] = {
            "binary": 0, "numeric": 0, "categorical": 0, "multi": 0,
        }

    def summary(self) -> str:
        """One-line summary, handy for notebook prints."""
        return (
            f"EncodingBreakdown: {len(self.set_features)} set "
            f"({self.evidence_type_counts}), "
            f"{len(self.skipped_tokens)} skipped, "
            f"vector dim={self.n_features}"
        )


# =============================================================================
# Encoder
# =============================================================================

class DDXFeatureEncoder:
    """Type-aware DDXPlus feature encoder.

    Build the schema once from ``release_evidences.json``; encode patients
    into fixed-length float32 vectors for the XGBoost classifier. Schema
    serialises to JSON so a saved encoder + model pair stays usable.

    Evidence types in DDXPlus (data_type in the JSON):
      B  binary present/absent        -> 1 feature column
      C  categorical OR numeric scale -> 1 column (numeric / E_22)
                                         OR N columns (one-hot per value)
      M  multi-select                 -> N columns (one per possible value)

    Real DDXPlus: 208 B + 10 C (6 numeric + 4 categorical) + 5 M = 223
    evidences = 912 feature columns.

    Method groups:
      Training-time (raw tokens -> vector):
          encode_one(tokens)         single row + audit breakdown
          encode_batch(list_of_lists) many rows, fast, no per-row audit
          save(path)                 schema (only) -> JSON

      Inference-time (typed evidence dict -> vector):
          load(path)                 restore from saved schema
          encode_from_llm_output(d)  the dict an extractor produced

      Prompt-schema helper (single-shot extractor only):
          build_prompt_schema()      schema as a single text block
    """

    def __init__(self, evidences_meta: dict | None = None):
        # Public state — populated by _build() or by load().
        self.n_features: int = 0
        self.feature_names: list[str] = []
        self.schema: list[dict] = []
        self.evidences_meta: dict | None = None

        # Index lookup tables (built from `schema`).
        self._binary_lut: dict[str, int] = {}
        self._numeric_lut: dict[str, tuple[int, float]] = {}
        self._value_lut: dict[tuple[str, str], int] = {}
        # Set of every ev_id seen in the schema, regardless of type. Used to
        # distinguish "unknown ev_id" from "known ev_id, unknown value" in the
        # EncodingBreakdown audit trail.
        self._known_ev_ids: set[str] = set()

        # (value_code, label) options per ev_id, pre-computed in
        # _build_options_cache so build_prompt_schema does not re-walk the
        # full schema on every prompt build. Used only by the single-shot
        # extractor.
        self._options_cache: dict[str, list[tuple[str, str]]] = {}

        if evidences_meta is not None:
            self._build(evidences_meta)

    # -----------------------------------------------------------------
    # Schema construction
    # -----------------------------------------------------------------

    def _build(self, evidences_meta: dict) -> None:
        """Walk the raw evidence meta once and populate schema + lookup tables."""
        schema: list[dict] = []
        for ev_id in sorted(evidences_meta.keys()):
            meta = evidences_meta[ev_id]
            dt = meta["data_type"]
            pv = meta.get("possible-values", [])
            question = meta.get("question_en", "")

            if dt == "B":
                schema.append({
                    "feature": ev_id, "ev_id": ev_id, "ev_type": "binary",
                    "question": question,
                })
            elif dt == "C":
                pv_list = list(pv) if isinstance(pv, (list, tuple)) else []
                is_numeric = bool(pv_list) and all(
                    isinstance(v, (int, float)) for v in pv_list
                )
                if is_numeric:
                    # Numeric scale — store max for normalisation at encode time.
                    max_val = float(max(pv_list)) or 1.0
                    schema.append({
                        "feature": ev_id, "ev_id": ev_id, "ev_type": "numeric",
                        "max_val": max_val,
                        "values": [float(v) for v in pv_list],
                        "question": question,
                    })
                else:
                    # Plain categorical — one feature per possible value (one-hot).
                    vm = meta.get("value_meaning", {}) or {}
                    for val in pv_list:
                        val_key = str(val)
                        meaning = vm.get(val_key, {})
                        label = (
                            meaning.get("en", val_key)
                            if isinstance(meaning, dict) else str(meaning)
                        )
                        schema.append({
                            "feature": f"{ev_id}__{val_key}",
                            "ev_id": ev_id, "ev_type": "categorical",
                            "value": val_key, "label": label,
                            "question": question,
                        })
            elif dt == "M":
                # Multi-select — one feature per possible value.
                # DDXPlus M-types ship `possible-values` as a list (verified
                # against the real release_evidences.json — 5/5 M entries).
                vm = meta.get("value_meaning", {}) or {}
                pv_keys = list(pv) if isinstance(pv, (list, tuple)) else []
                for val in pv_keys:
                    val_key = str(val)
                    meaning = vm.get(val_key, {})
                    label = (
                        meaning.get("en", val_key)
                        if isinstance(meaning, dict) else str(meaning)
                    )
                    schema.append({
                        "feature": f"{ev_id}__{val_key}",
                        "ev_id": ev_id, "ev_type": "multi",
                        "value": val_key, "label": label,
                        "question": question,
                    })

        self.schema = schema
        self.feature_names = [s["feature"] for s in schema]
        self.n_features = len(schema)
        self.evidences_meta = evidences_meta
        self._build_lookups()
        self._build_options_cache()

        logger.info(
            "DDXFeatureEncoder: %d features (binary=%d numeric=%d cat+multi=%d)",
            self.n_features, len(self._binary_lut),
            len(self._numeric_lut), len(self._value_lut),
        )

    def _build_lookups(self) -> None:
        """Build the three index lookup tables + the known-ev_ids set from
        ``self.schema``. The latter lets ``encode_from_llm_output`` report
        unknown ev_ids distinctly from "known ev_id with unknown value".
        """
        self._binary_lut = {}
        self._numeric_lut = {}
        self._value_lut = {}
        self._known_ev_ids: set[str] = set()
        for idx, entry in enumerate(self.schema):
            t = entry["ev_type"]
            self._known_ev_ids.add(entry["ev_id"])
            if t == "binary":
                self._binary_lut[entry["ev_id"]] = idx
            elif t == "numeric":
                self._numeric_lut[entry["ev_id"]] = (idx, entry["max_val"])
            else:
                self._value_lut[(entry["ev_id"], entry["value"])] = idx

    def _build_options_cache(self) -> None:
        """Pre-compute ``{ev_id: [(value_code, label), ...]}`` for
        ``build_prompt_schema`` so each prompt build does not re-walk the
        full schema. Used only by the single-shot extractor.
        """
        cache: dict[str, list[tuple[str, str]]] = {}
        for entry in self.schema:
            if entry["ev_type"] in ("categorical", "multi"):
                cache.setdefault(entry["ev_id"], []).append(
                    (entry["value"], entry.get("label", entry["value"]))
                )
        self._options_cache = cache

    # -----------------------------------------------------------------
    # Encoding
    # -----------------------------------------------------------------

    def encode_one(
        self, tokens: Iterable[str]
    ) -> tuple[np.ndarray, EncodingBreakdown]:
        """Training-time. Encode one patient's raw EVIDENCES tokens. Returns (vec, breakdown)."""
        vec = np.zeros(self.n_features, dtype=np.float32)
        bd = EncodingBreakdown(self.n_features)
        for tok in tokens:
            self._apply_token(tok, vec, bd)
        return vec, bd

    def encode_from_llm_output(
        self, ev_dict: dict
    ) -> tuple[np.ndarray, EncodingBreakdown]:
        """Inference-time. Encode a typed evidence dict (the dict-shape both
        ``gpt4o_oneshot_extractor`` and ``embedder_gpt4o_mini_extractor``
        produce after their LLM call). Returns ``(vec, breakdown)``.

        The dict's value type implicitly tells us the evidence type:
            {"E_55": 1}                binary  — value is present
            {"E_22": 7}                numeric — raw scale value (we /max it)
            {"E_77": "V_3"}            categorical — pick one value-code
            {"E_91": ["V_2", "V_5"]}   multi-select — list of value-codes

        Skipped-token reasons recorded in the breakdown:
            "unknown ev_id"          — LLM hallucinated a code we've never seen
            "no matching C/M value"  — ev_id is known but value isn't valid
            "numeric parse failure"  — float() failed on the numeric path
        """
        vec = np.zeros(self.n_features, dtype=np.float32)
        bd = EncodingBreakdown(self.n_features)

        for ev_id, value in ev_dict.items():
            # Binary
            if ev_id in self._binary_lut:
                idx = self._binary_lut[ev_id]
                if _truthy(value):
                    vec[idx] = 1.0
                    bd.set_features.append((self.feature_names[idx], 1.0, ev_id))
                    bd.evidence_type_counts["binary"] += 1

            # Numeric scale
            elif ev_id in self._numeric_lut:
                idx, max_val = self._numeric_lut[ev_id]
                try:
                    norm = max(0.0, min(float(value) / max_val, 1.0))
                    vec[idx] = norm
                    bd.set_features.append(
                        (self.feature_names[idx], float(value), f"{ev_id}={value}")
                    )
                    bd.evidence_type_counts["numeric"] += 1
                except (TypeError, ValueError):
                    bd.skipped_tokens.append(
                        (f"{ev_id}={value}", "numeric parse failure")
                    )

            # Categorical / multi-select (or unknown ev_id)
            else:
                # Distinguish "ev_id not in schema at all" from
                # "ev_id known but no matching value" — both fall here, but
                # they are different bugs to chase in the audit trail.
                if ev_id not in self._known_ev_ids:
                    bd.skipped_tokens.append((str(ev_id), "unknown ev_id"))
                    continue
                vals = value if isinstance(value, list) else [value]
                for v in vals:
                    idx = self._value_lut.get((ev_id, str(v)))
                    if idx is None:
                        bd.skipped_tokens.append(
                            (f"{ev_id}={v}", "no matching C/M value")
                        )
                        continue
                    vec[idx] = 1.0
                    bd.set_features.append(
                        (self.feature_names[idx], 1.0, f"{ev_id}={v}")
                    )
                    bd.evidence_type_counts[
                        "multi" if isinstance(value, list) else "categorical"
                    ] += 1

        return vec, bd

    def encode_batch(self, batch_tokens: list[list[str]]) -> np.ndarray:
        """Training-time. Encode many token lists at once. Returns (N, n_features) float32.

        Skips per-row breakdowns to keep memory flat for full-dataset training.
        """
        n = len(batch_tokens)
        X = np.zeros((n, self.n_features), dtype=np.float32)
        for i, toks in enumerate(batch_tokens):
            for t in toks:
                self._apply_token(t, X[i], None)
        return X

    # -----------------------------------------------------------------
    # Prompt-schema helper — single-shot extractor only
    # -----------------------------------------------------------------

    def build_prompt_schema(self, max_evidences: int = 300) -> str:
        """Build a multi-line text block listing every evidence in the
        schema with its English question and (for C / M types) the valid
        value codes + labels. Used by ``src.llm.gpt4o_oneshot_extractor``
        to embed the full schema in a single prompt.

        Output shape (truncated example):
            E_167 [BINARY]  "Do you have a fever?"
                -> include E_167: 1  if true; omit if false/unknown
            E_55 [CATEGORICAL]  "What is the quality of your pain?"
                -> include E_55: "<one code from below>"
                  V_1 = sharp
                  V_2 = dull
                  V_3 = burning
            ...

        Parameters
        ----------
        max_evidences : int
            Hard cap on how many evidences appear in the block. Defaults
            to 300 — comfortably above the real 223. Acts as a runaway
            guard if the schema ever balloons.
        """
        lines: list[str] = []
        seen: set[str] = set()
        for entry in self.schema:
            ev_id = entry["ev_id"]
            if ev_id in seen:
                continue
            seen.add(ev_id)
            if len(seen) > max_evidences:
                lines.append(f"... (total {len(seen)} evidences)")
                break

            t = entry["ev_type"]
            question = entry["question"]
            if t == "binary":
                lines.append(
                    f'  {ev_id} [BINARY]  "{question}"\n'
                    f'      -> include {ev_id}: 1  if true; omit if false/unknown'
                )
            elif t == "numeric":
                max_v = int(entry["max_val"])
                vals = [int(v) for v in entry.get("values", range(max_v + 1))]
                lines.append(
                    f'  {ev_id} [SCALE 0-{max_v}]  "{question}"\n'
                    f'      -> include {ev_id}: <integer from {vals[0]} to {vals[-1]}>'
                )
            elif t == "categorical":
                opts = self._options_cache.get(ev_id, [])
                opt_lines = "\n".join(f'        {v} = {l}' for v, l in opts)
                lines.append(
                    f'  {ev_id} [CATEGORICAL]  "{question}"\n'
                    f'      -> include {ev_id}: "<one code from below>"\n'
                    f'{opt_lines}'
                )
            elif t == "multi":
                opts = self._options_cache.get(ev_id, [])
                opt_lines = "\n".join(f'        {v} = {l}' for v, l in opts)
                lines.append(
                    f'  {ev_id} [MULTI-SELECT]  "{question}"\n'
                    f'      -> include {ev_id}: ["V_xx", ...]  (all codes that apply)\n'
                    f'{opt_lines}'
                )
        return "\n".join(lines)

    # -----------------------------------------------------------------
    # Persistence — schema only; the model lives elsewhere.
    # -----------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Training-time. Save encoder schema to JSON. Self-contained — reload
        needs no other file. Payload shape: {n_features, feature_names, schema}.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "n_features": self.n_features,
            "feature_names": self.feature_names,
            "schema": self.schema,
        }
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str))
        logger.info(
            "DDXFeatureEncoder saved -> %s (%d features)", path, self.n_features
        )

    @classmethod
    def load(cls, path: str | Path) -> "DDXFeatureEncoder":
        """Inference-time. Reload a saved encoder from JSON. Lookup tables
        and the prompt-schema options cache are rebuilt from the schema.
        ``evidences_meta`` is left as None — the original
        ``release_evidences.json`` is not needed once the schema is frozen.
        """
        with open(Path(path)) as fh:
            payload = json.load(fh)
        obj = cls()
        obj.schema = payload["schema"]
        obj.feature_names = payload["feature_names"]
        obj.n_features = payload["n_features"]
        obj.evidences_meta = None
        obj._build_lookups()
        obj._build_options_cache()
        return obj

    # -----------------------------------------------------------------
    # Internal: apply one DDXPlus token to a vector slot
    # -----------------------------------------------------------------

    def _apply_token(
        self, tok: str, vec: np.ndarray, bd: EncodingBreakdown | None
    ) -> None:
        """Resolve one DDXPlus token to its feature slot and write its value.

        Token shapes:
            "E_55"            binary present
            "E_22_@_7"        C-numeric: ev_id _@_ value
            "E_77_@_V_3"      C-categorical or M: ev_id _@_ value-code
        """
        if "_@_" in tok:
            ev_id, val_str = tok.split("_@_", 1)
            # Numeric scale
            if ev_id in self._numeric_lut:
                idx, max_val = self._numeric_lut[ev_id]
                try:
                    vec[idx] = float(val_str) / max_val
                    if bd is not None:
                        bd.set_features.append(
                            (self.feature_names[idx], float(val_str), tok)
                        )
                        bd.evidence_type_counts["numeric"] += 1
                except (ValueError, TypeError):
                    if bd is not None:
                        bd.skipped_tokens.append((tok, "numeric parse failure"))
                return
            # Categorical / multi
            idx = self._value_lut.get((ev_id, val_str))
            if idx is not None:
                vec[idx] = 1.0
                if bd is not None:
                    bd.set_features.append((self.feature_names[idx], 1.0, tok))
                    bd.evidence_type_counts[self.schema[idx]["ev_type"]] += 1
                return
            if bd is not None:
                bd.skipped_tokens.append((tok, "no matching C/M value"))
            return

        # Plain binary token
        idx = self._binary_lut.get(tok)
        if idx is not None:
            vec[idx] = 1.0
            if bd is not None:
                bd.set_features.append((self.feature_names[idx], 1.0, tok))
                bd.evidence_type_counts["binary"] += 1
        elif bd is not None:
            bd.skipped_tokens.append((tok, "unknown binary token"))


# =============================================================================
# Statement helpers — reverse validation (vector / tokens -> readable text)
# =============================================================================

def tokens_to_statements(
    token_list: list[str], evidence_meta: dict | None = None
) -> list[str]:
    """Convert raw EVIDENCES tokens to readable clinical statements."""
    out: list[str] = []
    for tok in token_list:
        if "_@_" in tok:
            ev_id, val = tok.split("_@_", 1)
            out.append(_value_label(ev_id, val, evidence_meta))
        else:
            out.append(_binary_label(tok, evidence_meta, present=True))
    return out


def evidence_dict_to_statements(
    evidence_dict: dict,
    evidence_meta: dict | None = None,
    include_absent: bool = False,
) -> list[str]:
    """Convert a typed evidence dict to readable clinical statements.

    Dispatch order — value type first, schema consulted only to disambiguate
    numeric C-types (e.g. {"E_56": 3}) from binary truthy ints
    (e.g. {"E_91": 1}). Both are int and truthy; without the schema check
    the numeric scale value would lose its number ("Patient reports: How
    intense is the pain?" instead of "How intense is the pain? -> 3").

    If ``evidence_meta`` is None, numeric C-types fall through to the
    binary branch (legacy behavior). Pass ``evidence_meta`` for accurate
    numeric rendering.
    """
    out: list[str] = []
    for code in sorted(evidence_dict.keys()):
        val = evidence_dict[code]
        meta = (evidence_meta or {}).get(code, {}) or {}
        possible_vals = meta.get("possible-values") or []
        is_c_numeric = (
            meta.get("data_type") == "C"
            and bool(possible_vals)
            and all(isinstance(v, (int, float)) for v in possible_vals)
        )

        if isinstance(val, list):
            # Multi-select: one statement per chosen value.
            for v in val:
                out.append(_value_label(code, str(v), evidence_meta))
        elif isinstance(val, str):
            # Categorical: render code + value.
            out.append(_value_label(code, val, evidence_meta))
        elif (
            is_c_numeric
            and isinstance(val, (int, float))
            and not isinstance(val, bool)   # bool subclasses int in Python — exclude
        ):
            # Numeric scale: render the actual number.
            out.append(_value_label(code, str(val), evidence_meta))
        elif val:
            # Binary truthy (1, True, or any other truthy value not handled above).
            out.append(_binary_label(code, evidence_meta, present=True))
        elif include_absent:
            # Binary falsy + caller wants explicit denials.
            out.append(_binary_label(code, evidence_meta, present=False))
    return out


def statements_to_conversation_block(
    statements: list[str], header: str = "Clinical Summary"
) -> str:
    """Format a list of statements into a labelled text block."""
    if not statements:
        return f"[{header}]\nNo evidence statements available."
    body = "\n".join(f"- {s}" for s in statements)
    return f"[{header}]\n{body}"


# -----------------------------------------------------------------------------
# Internal helpers for the statement renderers
# -----------------------------------------------------------------------------

def _ev_question(ev_id: str, evidence_meta: dict | None) -> str:
    """Return the English question text for an evidence id (best effort)."""
    if not evidence_meta:
        return ev_id.replace("_", " ")
    meta = evidence_meta.get(ev_id, {}) or {}
    return (meta.get("question_en") or meta.get("name") or ev_id).strip()


def _ev_value_text(ev_id: str, val: str, evidence_meta: dict | None) -> str:
    """Return the English label for an evidence value code (best effort)."""
    if not evidence_meta:
        return val.replace("_", " ")
    meta = evidence_meta.get(ev_id, {}) or {}
    entry = (meta.get("value_meaning") or {}).get(val)
    if isinstance(entry, dict):
        return entry.get("en") or entry.get("fr") or val.replace("_", " ")
    if entry:
        return str(entry)
    return val.replace("_", " ")


def _binary_label(
    ev_id: str, evidence_meta: dict | None, present: bool = True
) -> str:
    """Render a binary evidence as a clinical statement."""
    name = _ev_question(ev_id, evidence_meta)
    verb = "reports" if present else "denies"
    return f"Patient {verb}: {name}"


def _value_label(ev_id: str, val: str, evidence_meta: dict | None) -> str:
    """Render a categorical / multi-select / numeric-scale evidence."""
    name = _ev_question(ev_id, evidence_meta)
    val_text = _ev_value_text(ev_id, val, evidence_meta)
    return f"{name} -> {val_text}"
