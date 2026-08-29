"""
llm_tool.py
Evaluation Agent: sends one supplier's proposal text + the active criteria
list to an LLM and asks for a strict-JSON, evidence-grounded scorecard.

The LLM is ONLY allowed to judge proposal content (scores, justification,
evidence, risks). It must NEVER compute weighted totals, benchmarks,
tie-breaks, or ranks -- that is done later by ranking_tool.py in pure
deterministic Python.

This module always makes a REAL LLM call. Provider resolution mirrors the
earlier AutoGen coding-agent project's convention:
  1. explicit api_key/base_url arguments
  2. OPENROUTER_API_KEY env var -> OpenRouter (recommended; one key, many
     models, free-tier options for a class project)
  3. ANTHROPIC_API_KEY env var -> direct Anthropic call
  4. OPENAI_API_KEY env var -> direct OpenAI call
If none of those resolve, resolve_provider() raises a clear ValueError --
there is no offline simulator to fall back to.
"""

import os
import json

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL_OPENROUTER = "openai/gpt-4o-mini"
DEFAULT_MODEL_OPENAI = "gpt-4o-mini"
DEFAULT_MODEL_ANTHROPIC = "claude-sonnet-4-6"
# max_tokens is capped to avoid OpenRouter 402 "insufficient credits"
# errors on free/low-balance accounts, which are triggered by the
# request's token budget, not actual usage.
DEFAULT_MAX_TOKENS = 800


def build_prompt(supplier_name: str, proposal_text: str, criteria: list) -> str:
    criteria_lines = "\n".join(
        f'- criterion_id={c["criterion_id"]}, name="{c["name"]}", '
        f'max_score={c["max_score"]}, focus="{c["description"]}"'
        for c in criteria
    )
    return f"""You are an impartial procurement evaluator.

Supplier: {supplier_name}

Active evaluation criteria (you must return exactly one result for every
criterion listed, using the same criterion_id):
{criteria_lines}

Supplier proposal text (use ONLY evidence found in this text; do not invent
facts that are not present):
\"\"\"
{proposal_text[:12000]}
\"\"\"

Instructions:
1. Score each criterion from 0 to its max_score based only on evidence in
   the text above.
2. Provide a short justification and a direct quote/paraphrase as evidence
   for each score.
3. List any notable risks you observe.
4. Provide a one or two sentence overall_summary.
5. Output ONLY valid JSON, no markdown fences, no commentary, matching
   exactly this schema:

{{
  "supplier_name": "string",
  "criteria": [
    {{"criterion_id": int, "score": number, "max_score": number,
      "justification": "string", "evidence": "string"}}
  ],
  "risks": ["string", ...],
  "overall_summary": "string"
}}
"""


def resolve_provider(model: str = None, api_key: str = None, base_url: str = None,
                      provider: str = None) -> dict:
    """
    Resolves which LLM backend a call should use, in priority order:
      1. explicit api_key (+ optional base_url / model / provider) passed by the caller
      2. OPENROUTER_API_KEY env var  -> OpenRouter, model defaults to
         "openai/gpt-4o-mini" (OpenRouter's provider-prefixed naming)
      3. ANTHROPIC_API_KEY env var   -> direct Anthropic call
      4. OPENAI_API_KEY env var      -> direct OpenAI call

    provider: only meaningful together with an explicit api_key -- hints
    which backend that key belongs to: "openrouter" (default if omitted),
    "anthropic", or "openai". Without this hint, an explicit api_key is
    assumed to be an OpenRouter key (this project's recommended provider),
    which would be wrong for an explicitly-Anthropic or -OpenAI key -- so
    any caller accepting a user-chosen provider alongside a user-entered
    key (e.g. a UI with a provider dropdown) should always pass this.

    Returns {"provider": "anthropic" | "openai_compatible", "api_key": ...,
             "model": ..., "base_url": ... (only for openai_compatible)}

    Raises ValueError if none resolve -- there is no fallback.
    """
    if api_key:
        if provider == "anthropic":
            return {
                "provider": "anthropic",
                "api_key": api_key,
                "model": model or DEFAULT_MODEL_ANTHROPIC,
            }
        if provider == "openai":
            return {
                "provider": "openai_compatible",
                "api_key": api_key,
                "base_url": base_url,  # None -> official OpenAI endpoint
                "model": model or DEFAULT_MODEL_OPENAI,
            }
        # provider == "openrouter" or unspecified: default assumption
        return {
            "provider": "openai_compatible",
            "api_key": api_key,
            "base_url": base_url or OPENROUTER_BASE_URL,
            "model": model or DEFAULT_MODEL_OPENROUTER,
        }

    openrouter_key = os.environ.get("OPENROUTER_API_KEY")
    if openrouter_key:
        return {
            "provider": "openai_compatible",
            "api_key": openrouter_key,
            "base_url": base_url or os.environ.get("OPENAI_API_BASE") or OPENROUTER_BASE_URL,
            "model": model or DEFAULT_MODEL_OPENROUTER,
        }

    anthropic_key = os.environ.get("ANTHROPIC_API_KEY")
    if anthropic_key:
        return {
            "provider": "anthropic",
            "api_key": anthropic_key,
            "model": model or DEFAULT_MODEL_ANTHROPIC,
        }

    openai_key = os.environ.get("OPENAI_API_KEY")
    if openai_key:
        return {
            "provider": "openai_compatible",
            "api_key": openai_key,
            "base_url": base_url or os.environ.get("OPENAI_API_BASE"),  # None -> official OpenAI endpoint
            "model": model or DEFAULT_MODEL_OPENAI,
        }

    raise ValueError(
        "No LLM API key found. Set one of: OPENROUTER_API_KEY "
        "(recommended -- one key, many models), ANTHROPIC_API_KEY, or "
        "OPENAI_API_KEY as an environment variable, or pass api_key=... "
        "explicitly."
    )


def call_llm_live(prompt: str, model: str = None, api_key: str = None,
                   base_url: str = None, max_tokens: int = None,
                   provider: str = None) -> str:
    """Makes one real LLM call and returns the raw text response.
    max_tokens caps the OUTPUT length of this single call (defaults to
    DEFAULT_MAX_TOKENS=800, comfortably enough for a 5-criterion JSON
    scorecard with short justifications) -- lower it further if you're on
    a tight token/credit budget, e.g. max_tokens=500. provider is only
    meaningful together with an explicit api_key -- see resolve_provider().
    """
    cfg = resolve_provider(model=model, api_key=api_key, base_url=base_url, provider=provider)
    tokens = max_tokens if max_tokens is not None else DEFAULT_MAX_TOKENS

    if cfg["provider"] == "anthropic":
        import anthropic
        client = anthropic.Anthropic(api_key=cfg["api_key"])
        response = client.messages.create(
            model=cfg["model"],
            max_tokens=tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(b.text for b in response.content if b.type == "text")

    # openai_compatible: covers OpenRouter (base_url set) and direct OpenAI
    # (base_url=None, uses the official endpoint)
    from openai import OpenAI
    client = OpenAI(api_key=cfg["api_key"], base_url=cfg.get("base_url"))
    extra_headers = None
    if cfg.get("base_url") == OPENROUTER_BASE_URL:
        # Optional but recommended by OpenRouter for attribution/rate-limit tracking
        extra_headers = {"X-Title": "Agentic RFP Evaluation"}
    response = client.chat.completions.create(
        model=cfg["model"],
        max_tokens=tokens,
        temperature=0,
        messages=[{"role": "user", "content": prompt}],
        extra_headers=extra_headers,
    )
    return response.choices[0].message.content


def evaluate_supplier(supplier_name: str, proposal_text: str, criteria: list,
                       model: str = None, api_key: str = None,
                       base_url: str = None, max_tokens: int = None,
                       provider: str = None) -> str:
    """
    Builds the evaluation prompt and makes a real LLM call, returning the
    raw JSON string response (not yet parsed/validated -- that's
    tools/validation_tool.py's job). model/api_key/base_url/max_tokens/
    provider are passed straight to resolve_provider()/call_llm_live();
    leave them None to resolve purely from environment variables. Raises
    ValueError if no API key resolves.
    """
    prompt = build_prompt(supplier_name, proposal_text, criteria)
    return call_llm_live(prompt, model=model, api_key=api_key,
                          base_url=base_url, max_tokens=max_tokens, provider=provider)
