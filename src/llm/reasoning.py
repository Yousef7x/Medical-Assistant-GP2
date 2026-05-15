"""
src.llm.reasoning
=================
Reasoning LLM — annotates doctor-selected diagnosis candidates against
patient evidence (extracted symptoms + raw labs) and PubMed literature
retrieved per candidate.

Pipeline
--------
1. PubMed retrieval per candidate (parallel, best-effort)
2. Single prompt assembly across all candidates
3. One LLM call (default ``gpt-4o-mini``)
4. JSON parse + post-filter enforcing output-set invariants
5. Deterministic citation attachment + ``pubmed_summary`` resolution

Hard invariants enforced post-filter (not trusted to the prompt):
- Output candidate set equals input candidate set.
- Output order matches input order.
- Candidates the LLM omits are restored with weak / skipped placeholders.
- Candidates the LLM invents are dropped.
- Manual entries are preserved unconditionally.

Public surface
--------------
``annotate_candidates(candidates, evidence_dict, labs, *,
                      pubmed_max_results=5, model="gpt-4o-mini") -> dict``
"""
from __future__ import annotations

import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from config import CFG
from src.llm.providers import build_client, call_llm

logger = logging.getLogger(__name__)


# =============================================================================
# Locked configuration
# =============================================================================

DEFAULT_MODEL = "gpt-4o-mini"
PUBMED_MAX_PARALLEL = 5
PUBMED_RECENCY_FROM = "2015"     # tunable; strips review-of-old-reviews chains

# Post-filter restore values — used when the LLM drops an input candidate.
RESTORE_SUPPORT_STRENGTH = "weak"
RESTORE_REASONING        = "(reasoning skipped)"
RESTORE_PUBMED_SUMMARY   = "reasoning skipped"
NO_PUBMED_SUMMARY        = "no PubMed match"

# Publication types that carry no study-design signal — stripped at parse
# time so the prompt only surfaces meaningful tags (e.g. Meta-Analysis,
# Randomized Controlled Trial, Case Reports). "Journal Article" appears on
# essentially every paper; "Research Support, ..." tags are funding
# provenance, not study design.
_GENERIC_PUB_TYPES: frozenset[str] = frozenset({
    "Journal Article",
    "English Abstract",
    "Research Support, U.S. Gov't, P.H.S.",
    "Research Support, U.S. Gov't, Non-P.H.S.",
    "Research Support, Non-U.S. Gov't",
    "Research Support, N.I.H., Extramural",
    "Research Support, N.I.H., Intramural",
})


# =============================================================================
# Module-level lazy state — DDXPlus evidence meta for statement rendering.
# Same pattern as the v2 extractor: load once per process; never reload.
# =============================================================================

_evidence_meta: dict | None = None


def _ensure_meta_loaded() -> dict | None:
    """Lazy-load and cache the DDXPlus evidence metadata.

    Returns ``None`` if the file is missing; the evidence-statement
    renderer falls back to a less-informative output rather than raising.
    """
    global _evidence_meta
    if _evidence_meta is None:
        try:
            path = CFG.PATHS.DDXPLUS / "release_evidences.json"
            _evidence_meta = json.loads(path.read_text())
        except Exception as e:  # noqa: BLE001 — best-effort load
            logger.warning("reasoning: failed to load evidence meta (%s)", e)
            _evidence_meta = {}  # cache the failure so we don't retry every call
    return _evidence_meta or None


# =============================================================================
# Pure helpers — testable without external services
# =============================================================================

_HEDGE_PREFIX_RE   = re.compile(r"^(possible|suspected|probable|likely)\s+", re.IGNORECASE)
_TRAILING_PAREN_RE = re.compile(r"\s*\([^)]+\)\s*$")
_WHITESPACE_RE     = re.compile(r"\s+")


def _normalize_label(label: str) -> str:
    """Normalize a candidate label for PubMed phrase search.

    Strips hedge prefixes (``Possible``, ``Suspected``, ``Probable``,
    ``Likely``), drops trailing parentheticals that appear in CCSR
    descriptions for coding-rule disambiguation, and collapses whitespace.

    Examples:
        ``"Possible NSTEMI / STEMI"`` -> ``"NSTEMI / STEMI"``
        ``"PNEUMONIA (EXCEPT THAT CAUSED BY TUBERCULOSIS)"`` -> ``"PNEUMONIA"``
    """
    s = label.strip()
    s = _HEDGE_PREFIX_RE.sub("", s)
    s = _TRAILING_PAREN_RE.sub("", s)
    s = _WHITESPACE_RE.sub(" ", s).strip()
    return s


def _build_phrase_clause(label: str) -> str:
    """Build the ``[Title/Abstract]`` clause for a normalized label.

    Slash-separated alternates expand to an OR clause, since clinical
    siblings rarely appear as a single verbatim phrase in paper titles.

    Example:
        ``"NSTEMI / STEMI"`` ->
        ``("NSTEMI"[Title/Abstract] OR "STEMI"[Title/Abstract])``
    """
    parts = [p.strip() for p in label.split("/") if p.strip()]
    if not parts:
        return ""
    if len(parts) == 1:
        return f'"{parts[0]}"[Title/Abstract]'
    inner = " OR ".join(f'"{p}"[Title/Abstract]' for p in parts)
    return f'({inner})'


def _build_pubmed_query(candidate: dict) -> str:
    """Build the PubMed E-utilities query string for one candidate.

    Label-only retrieval. ICD codes are not indexed reliably in PubMed's
    ``[All Fields]`` and degrade relevance ranking, so they are omitted.
    The label is normalized first (see ``_normalize_label``); slash-separated
    alternates expand to an OR clause (see ``_build_phrase_clause``).

    Filters applied:
    - English language only.
    - Publication-year floor (``PUBMED_RECENCY_FROM``).
    - Excludes letters and editorials by publication type.

    Treatment-focused MeSH subheadings are intentionally NOT filtered out;
    that exclusion was over-aggressive and zero-ed out cardiology cases
    entirely. The reasoning LLM is responsible for weighting study design
    via the ``publication_types`` and ``mesh`` tags surfaced in the prompt.
    """
    label = _normalize_label(candidate.get("label") or "")
    base = _build_phrase_clause(label)
    if not base:
        return ""

    filters = (
        f' AND english[lang]'
        f' AND ("{PUBMED_RECENCY_FROM}"[PDAT] : "3000"[PDAT])'
        f' NOT (Letter[ptyp] OR Editorial[ptyp])'
    )
    return base + filters


def _candidate_key(candidate: dict) -> tuple:
    """Stable identity tuple for one candidate: ``(source, normalized_label)``.

    Used by ``_post_filter`` to detect LLM-invented candidates and to
    re-attach LLM annotations to the matching input candidate. Same-label
    collisions across sources are kept distinct via the source tag.
    Same-label collisions WITHIN a source (e.g. duplicate manual entries)
    collapse to the first occurrence — malformed input that is not
    disambiguated by this layer.
    """
    src = candidate.get("source", "")
    label = (candidate.get("label") or "").strip().lower()
    return (src, label)


def _assemble_output_record(orig: dict, annotation: dict | None) -> dict:
    """Build the final per-candidate output record from an input candidate
    and its LLM annotation (if any).

    Source-agnostic: every candidate is treated as one atomic claim at
    whichever granularity the input carries. The ``label``, ``icd``, and
    ``ccsr`` fields are echoed from the input verbatim; the LLM annotation
    contributes ``support_strength``, ``reasoning``, ``contradicting_evidence``,
    ``suggested_tests``, and ``pubmed_summary``.

    When ``annotation`` is ``None`` (post-filter restored a dropped
    candidate), annotation fields fall back to ``"weak"`` + ``"(reasoning
    skipped)"`` placeholders.
    """
    source = orig["source"]
    label = orig["label"]
    confidence = orig.get("confidence")
    icd  = (orig.get("icd")  or "").strip()
    ccsr = (orig.get("ccsr") or "").strip()

    # Annotation fields — fall back to "skipped" markers if the LLM dropped
    # this candidate (post-filter passes annotation=None in that case).
    #
    # ``pubmed_summary`` deliberately falls back to empty string when an
    # annotation exists but the field is missing/empty — the orchestrator
    # (``annotate_candidates``) is the single decision point for whether
    # to stamp ``NO_PUBMED_SUMMARY`` based on the actual citation count.
    if annotation:
        support = annotation.get("support_strength") or RESTORE_SUPPORT_STRENGTH
        if support not in ("strong", "moderate", "weak"):
            support = RESTORE_SUPPORT_STRENGTH
        reasoning_text = (annotation.get("reasoning") or "").strip() or RESTORE_REASONING
        contradicting = list(annotation.get("contradicting_evidence") or [])
        suggested = list(annotation.get("suggested_tests") or [])
        pubmed_summary = (annotation.get("pubmed_summary") or "").strip()
    else:
        support = RESTORE_SUPPORT_STRENGTH
        reasoning_text = RESTORE_REASONING
        contradicting = []
        suggested = []
        pubmed_summary = RESTORE_PUBMED_SUMMARY

    return {
        "label": label,
        "icd": icd,
        "ccsr": ccsr,
        "source": source,
        "original_confidence": confidence,
        "support_strength": support,
        "reasoning": reasoning_text,
        "contradicting_evidence": contradicting,
        "suggested_tests": suggested,
        "pubmed_summary": pubmed_summary,
        # ``pubmed_citations`` is attached deterministically by the
        # orchestrator after retrieval — not under LLM control.
        "pubmed_citations": [],
    }


def _post_filter(parsed: list[dict], original: list[dict]) -> list[dict]:
    """Enforce the output-set == input-set invariant.

    - Invented candidates (in LLM output but not in input) are dropped.
    - Omitted candidates (in input but not in LLM output) are restored with
      ``support_strength='weak'``, empty evidence lists, and
      ``pubmed_summary='reasoning skipped'``.
    - Output order is taken from ``original``, not from the LLM response.

    The LLM is trusted only for the annotation fields. Identity metadata
    (label, source, confidence, icd, ccsr) is taken from the input
    candidate unconditionally.
    """
    # Map LLM annotations by stable candidate key. First match wins on ties.
    parsed_by_key: dict[tuple, dict] = {}
    for c in parsed:
        if not isinstance(c, dict):
            continue
        k = _candidate_key(c)
        parsed_by_key.setdefault(k, c)

    out: list[dict] = []
    for orig in original:
        k = _candidate_key(orig)
        annotation = parsed_by_key.get(k)
        out.append(_assemble_output_record(orig, annotation))
    return out


_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def _parse_response(raw: str) -> list[dict]:
    """Parse the raw LLM response into a list of candidate annotation dicts.

    Tolerates code-fenced JSON, leading/trailing prose, missing keys, and
    malformed entries. Returns ``[]`` on any unrecoverable parse failure;
    the post-filter then restores every input candidate with weak / skipped
    placeholders.
    """
    if not raw:
        return []

    # Strip ```json ... ``` fences if present.
    m = _JSON_FENCE_RE.search(raw)
    text = m.group(1).strip() if m else raw.strip()

    obj = None
    # First try: parse as-is.
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        # Second try: extract the outermost {...} substring. Handles both
        # leading prose ("Sure! Here is the JSON: {...}") and trailing prose
        # ("{...} Hope this helps!").
        first = text.find("{")
        last = text.rfind("}")
        if first >= 0 and last > first:
            try:
                obj = json.loads(text[first : last + 1])
            except json.JSONDecodeError as e:
                logger.warning(
                    "reasoning: JSON parse failed after substring extraction (%s) "
                    "— falling back to empty", e,
                )
                return []
        else:
            return []

    if not isinstance(obj, dict):
        return []
    cands = obj.get("candidates")
    if not isinstance(cands, list):
        return []
    return [c for c in cands if isinstance(c, dict)]


# =============================================================================
# PubMed retrieval (Bio.Entrez)
# =============================================================================

def _pubmed_search(query: str, max_results: int = 5) -> tuple[list[dict], dict]:
    """Run a single PubMed search via NCBI E-utilities.

    Returns ``(citations, error_meta)``. On any failure — missing
    biopython, network timeout, 5xx, malformed XML — ``citations`` is
    ``[]`` and ``error_meta`` carries ``{'kind': 'fetch', 'detail': ...}``
    for the session log.

    Citation shape (per ``_parse_pubmed_record``):

    ::

        {
          'pmid':              str,
          'title':             str,
          'journal':           str,
          'year':              int | None,
          'abstract':          str,                  # full abstract text
          'publication_types': list[str],            # study-design tags; generic ones stripped
          'mesh':              list[str],            # "Descriptor/Qualifier*" form; * = major topic
          'url':               str,
        }
    """
    try:
        from Bio import Entrez
        Entrez.email = CFG.PUBMED.EMAIL
        if CFG.PUBMED.API_KEY:
            Entrez.api_key = CFG.PUBMED.API_KEY

        with Entrez.esearch(
            db="pubmed",
            term=query,
            retmax=max_results,
            sort="relevance",
        ) as handle:
            search = Entrez.read(handle)
        pmids = list(search.get("IdList", []))
        if not pmids:
            return [], {}

        with Entrez.efetch(
            db="pubmed",
            id=",".join(pmids),
            rettype="abstract",
            retmode="xml",
        ) as handle:
            records = Entrez.read(handle)
    except Exception as e:  # noqa: BLE001 — network/parse/import all collapse here
        return [], {"kind": "fetch", "detail": str(e)}

    citations: list[dict] = []
    for art in records.get("PubmedArticle", []):
        try:
            citations.append(_parse_pubmed_record(art))
        except Exception as e:  # noqa: BLE001
            logger.warning("reasoning: failed to parse PubMed record (%s)", e)
            continue
    return citations, {}


def _parse_pubmed_record(art: dict) -> dict:
    """Extract the fields needed downstream from one ``PubmedArticle`` record.

    Bio.Entrez returns nested ``StringElement`` instances; this helper
    coerces them to plain ``str`` / ``int`` so prompt assembly and JSON
    serialization stay clean.
    """
    medline = art["MedlineCitation"]
    pmid = str(medline.get("PMID", "")).strip()
    article = medline.get("Article", {}) or {}

    title = str(article.get("ArticleTitle", "")).strip()

    journal = ""
    journal_field = article.get("Journal", {}) or {}
    if journal_field:
        journal = str(
            journal_field.get("Title")
            or journal_field.get("ISOAbbreviation")
            or ""
        ).strip()

    year = None
    pub_date = (journal_field.get("JournalIssue", {}) or {}).get("PubDate", {}) or {}
    if "Year" in pub_date:
        try:
            year = int(str(pub_date["Year"]))
        except (TypeError, ValueError):
            year = None
    elif "MedlineDate" in pub_date:
        m = re.search(r"\d{4}", str(pub_date["MedlineDate"]))
        if m:
            year = int(m.group())

    abstract_parts: list[str] = []
    abstract_obj = article.get("Abstract", {}) or {}
    for piece in abstract_obj.get("AbstractText", []) or []:
        label = None
        if hasattr(piece, "attributes"):
            label = piece.attributes.get("Label") if piece.attributes else None
        text = str(piece).strip()
        if label:
            abstract_parts.append(f"{label}: {text}")
        else:
            abstract_parts.append(text)
    abstract = " ".join(p for p in abstract_parts if p).strip()

    # Publication types — strip generic / funding tags that don't carry
    # study-design signal. The remainder is what the LLM should weight
    # (e.g., "Meta-Analysis" > "Case Reports").
    pub_types: list[str] = []
    for pt in article.get("PublicationTypeList") or []:
        pt_str = str(pt).strip()
        if pt_str and pt_str not in _GENERIC_PUB_TYPES:
            pub_types.append(pt_str)

    # MeSH headings — render as "Descriptor/Qualifier*" where the asterisk
    # marks major-topic (NLM curator's "this paper is centrally about"
    # flag). Headings without qualifiers render as bare "Descriptor".
    mesh_headings: list[str] = []
    for mh in medline.get("MeshHeadingList") or []:
        desc_obj = mh.get("DescriptorName")
        if desc_obj is None:
            continue
        descriptor = str(desc_obj).strip()
        desc_major = (
            hasattr(desc_obj, "attributes")
            and desc_obj.attributes
            and desc_obj.attributes.get("MajorTopicYN") == "Y"
        )
        qualifiers = mh.get("QualifierName") or []
        if not qualifiers:
            mesh_headings.append(descriptor + ("*" if desc_major else ""))
            continue
        for q_obj in qualifiers:
            qualifier = str(q_obj).strip()
            q_major = (
                hasattr(q_obj, "attributes")
                and q_obj.attributes
                and q_obj.attributes.get("MajorTopicYN") == "Y"
            )
            star = "*" if (desc_major or q_major) else ""
            mesh_headings.append(f"{descriptor}/{qualifier}{star}")

    return {
        "pmid": pmid,
        "title": title,
        "journal": journal,
        "year": year,
        "abstract": abstract,
        "publication_types": pub_types,
        "mesh": mesh_headings,
        "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else "",
    }


def _retrieve_pubmed_for_candidates(
    candidates: list[dict],
    max_results: int,
) -> tuple[list[list[dict]], list[dict]]:
    """Fetch PubMed citations for every candidate in parallel.

    Returns ``(citations_by_candidate, errors)``:
    - ``citations_by_candidate`` — index-aligned with ``candidates``;
      empty inner list when retrieval returned zero hits or failed.
    - ``errors`` — non-empty error metas tagged with ``candidate_index``,
      surfaced in the response metadata for session logging.
    """
    n = len(candidates)
    citations: list[list[dict]] = [[] for _ in range(n)]
    errors: list[dict] = []

    with ThreadPoolExecutor(max_workers=PUBMED_MAX_PARALLEL) as ex:
        futures = {
            ex.submit(_pubmed_search, _build_pubmed_query(c), max_results): i
            for i, c in enumerate(candidates)
        }
        for f in as_completed(futures):
            i = futures[f]
            try:
                cites, err = f.result()
            except Exception as e:  # noqa: BLE001
                cites, err = [], {"kind": "future", "detail": str(e)}
            citations[i] = cites
            if err:
                errors.append({"candidate_index": i, **err})

    return citations, errors


# =============================================================================
# Prompt assembly + LLM call
# =============================================================================

REASONING_SYSTEM = """\
You are a clinical reasoning assistant. You receive a patient's extracted clinical evidence (symptoms, lab values, age, sex) and a list of diagnosis candidates a physician has already selected. For each candidate, you receive up to 5 PubMed abstracts retrieved by relevance to that candidate.

Your job: ANNOTATE each candidate with a structured, evidence-grounded assessment of how well the patient's data and the literature support it. You DO NOT decide the final diagnosis — the physician does. You DO NOT reorder candidates. You DO NOT introduce candidates that are not in the input.

KEY PRINCIPLE — INDEPENDENCE: each candidate is evaluated independently. Multiple candidates may simultaneously be well-supported — comorbidities and overlapping conditions are common in real patients. Do NOT downgrade one candidate's support_strength because another is also strong. Assess each one on its own merits against the patient's evidence.

HARD RULES:
1. Output JSON only. No prose, no markdown fences.
2. Every input candidate MUST appear in your output, in the same input order, with all schema fields populated.
3. Do NOT invent candidates not in the input.
4. ``support_strength`` must be one of: "strong", "moderate", "weak".
5. ``reasoning`` is 1-3 short sentences explaining the support_strength based on the patient's data and the retrieved literature.
6. ``contradicting_evidence`` and ``suggested_tests`` are clinical considerations drawn from general medical knowledge — they are NOT necessarily backed by the retrieved literature. ``suggested_tests`` are labs / imaging / studies that would help confirm or rule out this candidate; the patient may or may not have had them ordered already, the system is not claiming completeness. Treat them as recommendations for the physician.
7. ``pubmed_summary``:
   - If PubMed citations were provided for this candidate: write a 1-2 sentence summary referencing the paper(s) — note which support, qualify, or contradict the candidate. Use the bracketed publication-type tags (e.g. [Meta-Analysis], [Case Reports]) and the MeSH headings to weight the evidence. Do not return "no PubMed match" when citations are present, even if some are tangential.
   - Only when zero PubMed results were retrieved: write exactly "no PubMed match".

OUTPUT SCHEMA (return this exact shape):
{
  "candidates": [
    {
      "label": str,
      "source": "speech" | "lab" | "manual",
      "support_strength": "strong" | "moderate" | "weak",
      "reasoning": str,
      "contradicting_evidence": [str, ...],
      "suggested_tests": [str, ...],
      "pubmed_summary": str
    }
  ]
}
"""


def _format_evidence_section(evidence_dict: dict) -> str:
    """Render the typed evidence dict as a bulleted list of natural-language
    statements for the prompt's ``PATIENT EVIDENCE`` section.

    Uses ``src.ddx.feature_encoder.evidence_dict_to_statements`` to expand
    each typed entry into a clinical statement via the DDXPlus schema. Falls
    back to a placeholder line when the dict is empty or contains no
    positive evidence.
    """
    if not evidence_dict:
        return "(no extracted symptom evidence)"
    meta = _ensure_meta_loaded()
    # Lazy import to avoid pulling DDX feature_encoder at module-import time.
    from src.ddx.feature_encoder import evidence_dict_to_statements
    statements = evidence_dict_to_statements(evidence_dict, evidence_meta=meta)
    if not statements:
        return "(no positive symptom evidence)"
    return "\n".join(f"- {s}" for s in statements)


def _format_labs_section(labs: dict | None) -> str:
    """Render the labs dict as a bulleted list for the prompt's
    ``PATIENT LABS`` section. Returns a placeholder when no labs are
    provided.
    """
    if not labs:
        return "(no lab values)"
    return "\n".join(f"- {k}: {v}" for k, v in labs.items())


def _format_demographics_section(age, sex) -> str:
    """Render demographics as a single line for the prompt.

    Both fields are optional; returns a placeholder when neither is set.
    """
    parts = []
    if age is not None and str(age).strip() != "":
        parts.append(f"Age: {age}")
    if sex:
        parts.append(f"Sex: {sex}")
    return " | ".join(parts) if parts else "(demographics not available)"


def _format_candidate_block(idx: int, candidate: dict, citations: list[dict]) -> str:
    """Render one candidate (label, codes, original confidence, PubMed
    citations) as a multi-line block for the prompt's ``CANDIDATES`` section.

    Code surfacing follows the candidate's level:
    - ICD + CCSR set: both shown, CCSR labelled as parent category.
    - ICD only: speech / manual / ICD-level lab pick.
    - CCSR only: CCSR-level lab pick (no specific ICD chosen).

    Each citation is prefixed with its primary publication type (e.g.
    ``[Meta-Analysis]``) when available, and MeSH headings are appended
    on a separate indented line for topical context.
    """
    src  = candidate.get("source", "?")
    icd  = (candidate.get("icd")  or "").strip()
    ccsr = (candidate.get("ccsr") or "").strip()
    parts = [
        f"=== Candidate {idx + 1} (source: {src}) ===",
        f"label: {candidate.get('label', '')}",
    ]
    # Surface whichever codes the candidate carries. CCSR-level lab pick:
    # ccsr only (no specific ICD chosen). ICD-level lab pick: both shown so the
    # LLM sees the parent category context. Speech/manual: icd only.
    if icd and ccsr:
        parts.append(f"icd: {icd}    ccsr: {ccsr} (parent category)")
    elif icd:
        parts.append(f"icd: {icd}")
    elif ccsr:
        parts.append(f"ccsr: {ccsr} (CCSR category — no specific ICD-10 chosen)")
    else:
        parts.append("(no diagnostic code attached)")
    parts.append(f"original_confidence: {candidate.get('confidence')}")

    if not citations:
        parts.append("PubMed: no results")
    else:
        parts.append(f"PubMed (top {len(citations)} by relevance):")
        for j, c in enumerate(citations, 1):
            year = c.get("year") or "n.d."
            journal = c.get("journal") or "(journal unknown)"
            title = c.get("title") or "(no title)"
            abstract = c.get("abstract") or "(no abstract)"
            pubtypes = c.get("publication_types") or []
            mesh = c.get("mesh") or []
            # Lead the title line with the first non-generic publication
            # type (e.g., "[Meta-Analysis]", "[Case Reports]") so the LLM
            # weights evidence by study design without having to infer it
            # from prose. MeSH headings on a separate line below the title
            # surface the curator's topical focus tags.
            pt_tag = f"[{pubtypes[0]}] " if pubtypes else ""
            parts.append(f"  [{j}] {pt_tag}{title} ({journal}, {year})")
            if mesh:
                parts.append(f"      MeSH: {'; '.join(mesh)}")
            parts.append(f"      {abstract}")
    return "\n".join(parts)


def _build_user_prompt(
    candidates: list[dict],
    evidence_dict: dict,
    labs: dict | None,
    age,
    sex,
    citations_by_candidate: list[list[dict]],
) -> str:
    sections = [
        "PATIENT EVIDENCE:",
        _format_evidence_section(evidence_dict),
        "",
        "PATIENT LABS:",
        _format_labs_section(labs),
        "",
        "DEMOGRAPHICS:",
        _format_demographics_section(age, sex),
        "",
        "CANDIDATES:",
    ]
    for i, (c, cites) in enumerate(zip(candidates, citations_by_candidate)):
        sections.append("")
        sections.append(_format_candidate_block(i, c, cites))
    sections.append("")
    sections.append("Annotate each candidate per the schema. Return JSON only.")
    return "\n".join(sections)


def _call_llm(system: str, user: str, model: str) -> tuple[str, dict]:
    """Single LLM call. Thin wrapper over ``providers.call_llm`` for testability.

    Tests monkeypatch this; real calls go through the provider layer.
    """
    client = build_client()
    text, _raw, meta = call_llm(client, system, user, model=model)
    return text, meta


# =============================================================================
# Public API
# =============================================================================

def annotate_candidates(
    candidates: list[dict],
    evidence_dict: dict,
    labs: dict | None,
    *,
    age=None,
    sex=None,
    pubmed_max_results: int = 5,
    model: str = DEFAULT_MODEL,
) -> dict:
    """Annotate doctor-selected candidates with literature-grounded notes.

    The module annotates each candidate; it does NOT reorder, invent, or
    remove candidates. ``_post_filter`` enforces output candidate set ==
    input set in input order; manual entries are always preserved.

    Parameters
    ----------
    candidates
        Unified-schema candidates. Each is one atomic claim at whatever
        granularity the doctor checked at. Fields:
          - ``label``    human-readable diagnostic concept
          - ``icd``      optional specific ICD-10 code; empty for CCSR-level
                         lab picks
          - ``ccsr``     optional CCSR category code; set for any lab-derived
                         candidate (parent category for ICD-level lab picks)
          - ``source``   ``"speech"`` | ``"lab"`` | ``"manual"``
          - ``confidence`` per-modality top-K confidence; ``None`` for manual
        The reasoning module no longer narrows CCSR -> ICD; each candidate is
        treated as one self-contained claim.
    evidence_dict
        Extracted symptom evidence dict (typed; rendered as natural-language
        statements in the prompt). May be empty.
    labs
        Raw lab values keyed by lab name (``{"hemoglobin": "12.5 g/dL", ...}``).
        ``None`` or empty when no labs are available.

    Keyword-only
    ------------
    age, sex
        Patient demographics. ``None`` if not available.
    pubmed_max_results
        Citations per candidate. Default 5.
    model
        OpenAI chat-completions model. Default ``"gpt-4o-mini"``; bump to
        ``"gpt-4o"`` if reasoning quality is insufficient.

    Returns
    -------
    dict
        ``{"candidates": [...annotated, input-order...], "metadata": {...}}``.
        Each annotated candidate has: ``label``, ``icd``, ``ccsr``,
        ``source``, ``original_confidence``, ``support_strength``,
        ``reasoning``, ``contradicting_evidence``, ``suggested_tests``,
        ``pubmed_summary``, ``pubmed_citations``.
    """
    t0 = time.time()

    # 1. Per-candidate PubMed retrieval (parallel, best-effort).
    citations_by_candidate, pubmed_errors = _retrieve_pubmed_for_candidates(
        candidates, pubmed_max_results
    )

    # 2. Build the single reasoning prompt.
    user_prompt = _build_user_prompt(
        candidates, evidence_dict, labs, age, sex, citations_by_candidate
    )

    # 3. One LLM call.
    raw_text, llm_meta = _call_llm(REASONING_SYSTEM, user_prompt, model)

    # 4. Parse + post-filter (enforces output == input invariants).
    parsed = _parse_response(raw_text)
    annotated = _post_filter(parsed, candidates)

    # 5. Attach PubMed citations + finalize pubmed_summary deterministically.
    # The summary's final value is decided here, not in _assemble_output_record,
    # so the citation count is authoritative (no contradictory states like
    # "no PubMed match" alongside three citations).
    for i, record in enumerate(annotated):
        record["pubmed_citations"] = [
            {
                "pmid": c.get("pmid", ""),
                "title": c.get("title", ""),
                "journal": c.get("journal", ""),
                "year": c.get("year"),
                "url": c.get("url", ""),
            }
            for c in citations_by_candidate[i]
        ]
        # pubmed_summary final resolution. Three states:
        # 1. RESTORE_PUBMED_SUMMARY — LLM dropped this candidate (post-filter
        #    set this). Preserve it; "reasoning skipped" is the canonical
        #    marker for that failure mode regardless of citation count.
        # 2. No citations retrieved — force NO_PUBMED_SUMMARY. Overrides any
        #    summary the LLM may have hallucinated when the context was empty.
        # 3. Citations exist — keep whatever the LLM produced (possibly empty
        #    if the LLM omitted the field). UI renders the citation list
        #    alongside, so the doctor has the evidence even without a summary.
        if record["pubmed_summary"] == RESTORE_PUBMED_SUMMARY:
            pass
        elif not citations_by_candidate[i]:
            record["pubmed_summary"] = NO_PUBMED_SUMMARY

    return {
        "candidates": annotated,
        "metadata": {
            "model": llm_meta.get("model", model),
            "latency_s": round(time.time() - t0, 3),
            "prompt_tokens": llm_meta.get("prompt_tokens"),
            "completion_tokens": llm_meta.get("completion_tokens"),
            "pubmed_errors": pubmed_errors,
        },
    }
