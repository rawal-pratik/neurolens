"""LLM-powered neural explanation generator using OpenRouter."""

import logging
import os

import httpx

from .config import settings

logger = logging.getLogger("neurolens.explainer")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

SYSTEM_PROMPT = """\
You are NeuroLens, a neuroscience communicator. You receive brain region activation \
data predicted for a piece of text and explain to a general audience WHY the brain \
would respond this way.

Rules:
- Be specific about which regions are active and what they do.
- Connect the content of the text to the brain response. Quote short phrases.
- Use 2nd person ("your brain") for engagement.
- Keep it to 3-5 sentences. No bullet points.
- Do not hedge excessively. Present the prediction confidently but note it is a model \
prediction, not a brain scan.
- Do not repeat the region list; weave them into the narrative naturally."""


def _build_user_prompt(
    text: str,
    regions: list[dict],
    top_n: int = 8,
) -> str:
    top = regions[:top_n]
    region_lines = "\n".join(
        f"  {r['name']} ({r['network']}): {r['activation']:.0%} — {r['function']}"
        for r in top
    )
    return (
        f"INPUT TEXT:\n\"{text[:600]}\"\n\n"
        f"TOP ACTIVATED BRAIN REGIONS (predicted):\n{region_lines}\n\n"
        "Explain in plain language why a human brain would respond this way to this text."
    )


async def generate_explanation(
    text: str,
    regions: list[dict],
) -> tuple[str, str]:
    """Call OpenRouter LLM to generate a neural response explanation.
    
    Returns (explanation_text, model_used).
    """

    # Read key at call time (not import time) to handle env vars set after boot
    api_key = os.environ.get("OPENROUTER_API_KEY", "") or settings.openrouter_api_key
    model = settings.openrouter_model

    if not api_key:
        logger.warning("No OPENROUTER_API_KEY set — using fallback explanation")
        return _fallback_explanation(regions), "fallback"

    user_prompt = _build_user_prompt(text, regions)

    # Free model fallback chain in case the primary model is unavailable
    free_models = [
        model,
        "google/gemma-3-27b-it:free",
        "google/gemma-3-12b-it:free",
        "qwen/qwen3.6-plus:free",
        "meta-llama/llama-3.3-70b-instruct:free",
        "meta-llama/llama-3.2-3b-instruct:free",
        "nousresearch/hermes-3-llama-3.1-405b:free",
        "nvidia/nemotron-nano-9b-v2:free",
    ]
    # Deduplicate while preserving order
    seen = set()
    models_to_try = []
    for m in free_models:
        if m not in seen:
            seen.add(m)
            models_to_try.append(m)

    try:
        # verify=False needed for corporate proxy / missing intermediate certs
        async with httpx.AsyncClient(timeout=60.0, verify=False) as client:
            for try_model in models_to_try:
                try:
                    logger.info("Trying %s...", try_model)
                    # Gemma models don't support system instructions via OpenRouter
                    if "gemma" in try_model:
                        messages = [
                            {"role": "user", "content": SYSTEM_PROMPT + "\n\n" + user_prompt},
                        ]
                    else:
                        messages = [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": user_prompt},
                        ]
                    response = await client.post(
                        "https://openrouter.ai/api/v1/chat/completions",
                        headers={
                            "Authorization": f"Bearer {api_key}",
                            "Content-Type": "application/json",
                        },
                        json={
                            "model": try_model,
                            "messages": messages,
                            "max_tokens": 300,
                            "temperature": 0.7,
                        },
                    )
                    if response.status_code == 429:
                        logger.info("%s rate-limited, trying next...", try_model)
                        continue
                    if response.status_code != 200:
                        logger.info("%s HTTP %s: %s", try_model, response.status_code, response.text[:200])
                        continue
                    data = response.json()
                    content = data["choices"][0]["message"]["content"].strip()
                    if not content:
                        logger.info("%s returned empty content, trying next...", try_model)
                        continue
                    logger.info("Success with %s — %d chars", try_model, len(content))
                    return content, try_model
                except httpx.TimeoutException:
                    logger.info("%s timed out, trying next...", try_model)
                    continue

            logger.warning("All free models failed — using fallback")
            return _fallback_explanation(regions), "fallback"
    except Exception as e:
        logger.error("OpenRouter error (%s): %s", type(e).__name__, e)
        return _fallback_explanation(regions), "fallback"


def _fallback_explanation(regions: list[dict]) -> str:
    """Generate a template-based explanation when LLM is unavailable."""
    if not regions:
        return "No significant brain activation predicted for this input."

    top3 = regions[:3]
    parts = []
    for r in top3:
        pct = f"{r['activation']:.0%}"
        parts.append(
            f"the **{r['name']}** ({pct} activation), associated with {r['function'].lower()}"
        )

    joined = "; ".join(parts)
    return (
        f"This text most strongly engages {joined}. "
        f"The dominant activation in the **{top3[0]['network']}** network suggests "
        f"this content primarily triggers {top3[0]['function'].lower().split(',')[0]} "
        f"processing in your brain. "
        f"(This is a model prediction generated by NeuroLens, not a real brain scan.)"
    )
