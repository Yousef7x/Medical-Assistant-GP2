"""
src.llm.whisper
===============
Audio → transcript helper. Optional pyannote speaker diarization.

Imported by both DDX extractors via their ``extract_evidence_from_audio``
wrappers. The v2 extractor opts in to diarization (``diarize=True``); the v1
baseline does not.

Pure audio → text. No evidence-extraction logic lives here. Diarized output
uses ``D:`` / ``P:`` line prefixes.

Diarization requires ``pyannote.audio`` installed and ``HUGGINGFACE_TOKEN``
set in the environment (the model is gated on HF Hub — accept terms at
``pyannote/speaker-diarization-3.1`` once). Falls back to the plain Whisper
transcript on any failure.
"""
from __future__ import annotations

import logging
import os
import time
from pathlib import Path

logger = logging.getLogger(__name__)


# Default Whisper model size. Single-consumer default lives here, not in config.
DEFAULT_MODEL = "medium.en"   # tiny | base | small | medium | large (+ `.en` variants)

# Pyannote model — pinned for stable behavior.
DIARIZATION_MODEL = "pyannote/speaker-diarization-3.1"


class WhisperTranscriptionError(RuntimeError):
    """Raised when Whisper returns an empty or unusable transcript."""


class _DiarizationSkipped(RuntimeError):
    """Diarization couldn't run for an expected reason (missing package or
    token). Caller falls back to plain transcript."""


def transcribe_audio(
    audio_path: str | Path,
    model_name: str | None = None,
    diarize: bool = False,
) -> tuple[str, dict]:
    """Transcribe an audio file with Whisper, optionally adding speaker labels.

    When ``diarize=True``, runs pyannote on top and emits a ``D:`` / ``P:``-
    prefixed transcript (Doctor / Patient). Falls back to the plain Whisper
    transcript on any diarization failure.

    Parameters
    ----------
    audio_path : path to a .wav / .mp3 / .m4a / etc. file
    model_name : Whisper model size; defaults to ``DEFAULT_MODEL``
    diarize    : when True, run pyannote and produce a speaker-labelled transcript

    Returns
    -------
    (transcript, meta) where meta = {stage, model, latency_s, n_chars,
    file_name, diarized}.

    Raises
    ------
    FileNotFoundError              audio file is missing
    WhisperTranscriptionError      Whisper returned empty text
    """
    audio_path = Path(audio_path)
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    # Lazy import — `whisper` pulls torch + ffmpeg, both heavy.
    import whisper

    name = model_name or DEFAULT_MODEL
    logger.info("Transcribing '%s' with Whisper '%s'", audio_path.name, name)

    t0 = time.time()
    model = whisper.load_model(name)
    result = model.transcribe(str(audio_path))
    elapsed = round(time.time() - t0, 3)

    flat = (result.get("text") or "").strip()
    if not flat:
        raise WhisperTranscriptionError(
            f"Whisper returned an empty transcript for '{audio_path.name}'."
        )

    transcript = flat
    diarized = False
    if diarize:
        try:
            transcript = _diarize_with_pyannote(audio_path, result.get("segments") or [])
            diarized = True
        except _DiarizationSkipped as e:
            logger.warning("Diarization skipped (%s) — using plain transcript.", e)
        except Exception as e:  # noqa: BLE001 — any pyannote failure falls back
            logger.warning("Diarization failed (%s) — using plain transcript.", e)

    meta = {
        "stage":     "whisper",
        "model":     name,
        "latency_s": elapsed,
        "n_chars":   len(transcript),
        "file_name": audio_path.name,
        "diarized":  diarized,
    }
    return transcript, meta


def _diarize_with_pyannote(audio_path: Path, whisper_segments: list[dict]) -> str:
    """Run pyannote diarization and merge with Whisper segments.

    Returns a ``D:`` / ``P:``-prefixed transcript. Raises
    ``_DiarizationSkipped`` if pyannote isn't installed or
    ``HUGGINGFACE_TOKEN`` is missing.
    """
    try:
        from pyannote.audio import Pipeline
    except ImportError as e:
        raise _DiarizationSkipped(f"pyannote.audio import failed: {e}") from e

    hf_token = os.getenv("HUGGINGFACE_TOKEN") or os.getenv("HF_TOKEN")
    if not hf_token:
        raise _DiarizationSkipped("HUGGINGFACE_TOKEN env var not set")

    t0 = time.time()
    pipeline = Pipeline.from_pretrained(DIARIZATION_MODEL, token=hf_token)
    diarization = pipeline(str(audio_path))
    logger.info("Diarization done in %.1fs", time.time() - t0)

    return _merge_whisper_pyannote(whisper_segments, diarization)


def _merge_whisper_pyannote(whisper_segments, diarization) -> str:
    """Pair each Whisper segment with the speaker active at its midpoint.

    First chronological pyannote speaker -> ``D`` (Doctor); everyone else
    collapses to ``P`` (Patient). Adjacent same-speaker segments group
    into one line.
    """
    turns = sorted(
        ((turn.start, turn.end, speaker)
         for turn, _, speaker in diarization.itertracks(yield_label=True)),
        key=lambda t: t[0],
    )

    label_map: dict[str, str] = {}
    if turns:
        label_map[turns[0][2]] = "D"
        for _, _, spk in turns:
            label_map.setdefault(spk, "P")

    def speaker_at(t: float) -> str:
        for start, end, spk in turns:
            if start <= t <= end:
                return label_map.get(spk, "P")
        return "P"

    lines: list[str] = []
    current_speaker: str | None = None
    current_parts: list[str] = []
    for seg in whisper_segments:
        midpoint = (seg["start"] + seg["end"]) / 2
        spk = speaker_at(midpoint)
        if spk != current_speaker and current_parts:
            lines.append(f"{current_speaker}: {' '.join(current_parts).strip()}")
            current_parts = []
        current_speaker = spk
        current_parts.append(seg["text"].strip())
    if current_parts:
        lines.append(f"{current_speaker}: {' '.join(current_parts).strip()}")

    return "\n".join(lines)
