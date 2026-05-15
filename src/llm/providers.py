"""
src.llm.providers
=================
Thin wrappers around OpenAI and Anthropic SDKs. Each call returns
(text, raw_response, meta) so notebooks/sessions can log everything.

Call defaults (model name, temperature, max_tokens) live here as
module-level constants — they're single-consumer fixed defaults that don't
benefit from config-level indirection. Provider toggle and API keys still
come from `config.CFG.LLM` because they're env-driven.
"""
from __future__ import annotations

import time
from typing import Any

from config import CFG


# Default LLM call parameters. Override per-call via the keyword arguments.
# The single-shot extractor relies on these defaults; the production
# extractor passes ``model="gpt-4o-mini"`` explicitly inside its verifier.
DEFAULT_MODEL: str       = "gpt-4o"
DEFAULT_TEMPERATURE: float = 0.0
DEFAULT_MAX_TOKENS: int  = 2048


def build_client(provider: str | None = None) -> Any:
    """Return an OpenAI or Anthropic client based on CFG.LLM.PROVIDER."""
    p = (provider or CFG.LLM.PROVIDER).lower()
    if p == "anthropic":
        import anthropic
        return anthropic.Anthropic(api_key=CFG.LLM.ANTHROPIC_API_KEY)
    import openai
    return openai.OpenAI(api_key=CFG.LLM.OPENAI_API_KEY)


def call_openai(
    client: Any,
    system: str,
    user: str,
    *,
    model: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> tuple[str, Any, dict]:
    """Call OpenAI chat completion. Returns (text, raw, meta)."""
    model = model or DEFAULT_MODEL
    temperature = DEFAULT_TEMPERATURE if temperature is None else temperature
    max_tokens = max_tokens or DEFAULT_MAX_TOKENS

    t0 = time.time()
    resp = client.chat.completions.create(
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    elapsed = round(time.time() - t0, 3)
    text = resp.choices[0].message.content.strip()
    usage = getattr(resp, "usage", None)
    meta = {
        "provider": "openai",
        "model": model,
        "temperature": temperature,
        "latency_s": elapsed,
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
    }
    return text, resp, meta


def call_anthropic(
    client: Any,
    system: str,
    user: str,
    *,
    model: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> tuple[str, Any, dict]:
    """Call Anthropic messages API. Returns (text, raw, meta)."""
    model = model or DEFAULT_MODEL
    temperature = DEFAULT_TEMPERATURE if temperature is None else temperature
    max_tokens = max_tokens or DEFAULT_MAX_TOKENS

    t0 = time.time()
    resp = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        temperature=temperature,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    elapsed = round(time.time() - t0, 3)
    text = resp.content[0].text.strip()
    meta = {
        "provider": "anthropic",
        "model": model,
        "temperature": temperature,
        "latency_s": elapsed,
        "input_tokens": getattr(resp.usage, "input_tokens", None),
        "output_tokens": getattr(resp.usage, "output_tokens", None),
    }
    return text, resp, meta


def call_llm(
    client: Any,
    system: str,
    user: str,
    **kwargs,
) -> tuple[str, Any, dict]:
    """Provider-agnostic dispatch based on CFG.LLM.PROVIDER."""
    p = CFG.LLM.PROVIDER.lower()
    if p == "anthropic":
        return call_anthropic(client, system, user, **kwargs)
    return call_openai(client, system, user, **kwargs)
