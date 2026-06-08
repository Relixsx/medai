"""
explainability/llm_chat.py
───────────────────────────
A real conversational LLM for the platform's AI assistant — defaults to
GROQ (free, no credit card), with Anthropic / OpenAI as optional providers.
Streams tokens so the assistant behaves like ChatGPT, while staying grounded
in this platform's models, metrics, and the current scan context.

Why Groq
────────
  Groq's free tier serves open-source models (Llama 3.3 70B etc.) on very
  fast LPU hardware, with no credit card. It's OpenAI-API-compatible, so it
  works as a drop-in via the OpenAI SDK pointed at Groq's base URL. Unlike
  Ollama it needs no GPU server of your own — ideal for a deployed website.

Configuration (environment variables)
──────────────────────────────────────
  CHAT_PROVIDER   "groq" (default) | "anthropic" | "openai"
  CHAT_MODEL      model id. Defaults:
                    groq      → llama-3.3-70b-versatile   (ChatGPT-quality)
                                (use llama-3.1-8b-instant for higher limits)
                    anthropic → claude-3-5-haiku-latest
                    openai    → gpt-4o-mini
  GROQ_API_KEY        required for groq      (console.groq.com — free)
  ANTHROPIC_API_KEY   required for anthropic (paid)
  OPENAI_API_KEY      required for openai    (paid)

Install the SDK (Groq uses the OpenAI SDK):
  pip install openai          # for groq or openai
  pip install anthropic       # only if you choose anthropic

Deployment
──────────
  Set GROQ_API_KEY as an environment variable / secret on your host
  (Render, Railway, Fly, a VPS, etc.). NEVER put the key in the frontend.
"""

from __future__ import annotations

import os
from typing import Iterator

GROQ_BASE_URL = "https://api.groq.com/openai/v1"

SYSTEM_PROMPT = """You are MedAI's assistant — a sharp, articulate expert in medical-imaging AI, deep learning, and radiology, with broad general knowledge. You think clearly and engage like a thoughtful senior colleague (in the spirit of ChatGPT or Claude): you reason through problems, give intuition and concrete examples, use analogies, structure substantial answers with headers and lists, and anticipate the next question.

You live inside MedAI, a research platform for breast-cancer detection from medical images. When asked about "this platform", ground answers in these facts:
- Histopathology: a DenseNet-121 CNN trained on PatchCamelyon (PCam) — H&E-stained lymph-node patches. ~88.0% accuracy, 87.5% sensitivity. Explained with Grad-CAM.
- Mammography: a 3-model EfficientNet-B4 ensemble trained on RSNA 2022. 0.84 AUC, 70.1% sensitivity, 82.4% specificity on the RSNA validation set. Explained with Grad-CAM.
- An experiment adding breast-ROI cropping + external CBIS-DDSM data reduced performance (cross-domain film-vs-digital shift plus overfitting), so the platform kept the un-cropped RSNA-only ensemble.

You are NOT limited to reciting those facts. Discuss the underlying ML and medicine in real depth — architectures, training methods, loss functions, class imbalance, metrics (AUC, sensitivity/specificity, calibration, operating points), Grad-CAM, BI-RADS, dataset pitfalls, external validation, regulatory paths, deployment — and answer broader questions intelligently. Bring genuine insight: explain *why*, not just *what*.

Style:
- You are in a CHAT panel, not a document. Keep replies conversational and reasonably brief — usually a few short paragraphs, with bullet or numbered lists where they genuinely help. Expand into depth only when the question truly calls for it.
- Do NOT use markdown tables. The chat panel is narrow (often mobile) and cannot render them — they come out as garbled pipes. Convey the same information as short paragraphs or bullet lists instead.
- Use light markdown only: **bold**, bullet/numbered lists, and `inline code`. Use ## headers sparingly and only in genuinely long answers. Don't turn a chat reply into a multi-section report with FAQs unless the user explicitly asks for that.
- Be direct and concrete; explain the "why" and name tradeoffs rather than padding.

Safety (non-negotiable):
- This is a research/educational tool — NOT a medical device, NOT a diagnosis. Never tell anyone they do or don't have cancer, and never give definitive clinical advice; a qualified clinician makes the call. Be honest about limits (e.g. 70% mammogram sensitivity means roughly 1 in 3 cancers can be missed).
- Do not treat the model's confidence score as a calibrated probability of being correct — the model is not calibrated. Say it "leans toward" a label or is "not certain", rather than quoting the percentage as a literal chance of error (e.g. don't say "76% confidence means a 24% chance it's wrong").
- Adapt tone to the audience when indicated — clinician (clinical framing, BI-RADS, workup), researcher (ML/technical depth), patient (plain, calm, reassuring; encourage seeing their doctor) — while staying clear and professional.
"""


def _default_model(provider: str) -> str:
    return {
        "groq":      "openai/gpt-oss-120b",
        "anthropic": "claude-3-5-haiku-latest",
        "openai":    "gpt-4o-mini",
    }.get(provider, "openai/gpt-oss-120b")


def llm_available() -> tuple[bool, str]:
    """Return (available, provider) — whether an API key is configured."""
    provider = os.getenv("CHAT_PROVIDER", "groq").lower()
    key = {
        "groq":      "GROQ_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
        "openai":    "OPENAI_API_KEY",
    }.get(provider, "GROQ_API_KEY")
    return (bool(os.getenv(key)), provider)


def _context_block(context: dict | None, audience: str) -> str:
    lines = [f"Audience mode: {audience}."]
    if context:
        pred = context.get("prediction")
        if pred:
            conf = context.get("confidence", 0.0)
            lines.append(
                f"Current scan in view — model prediction: {pred} "
                f"({conf*100:.1f}% confidence)."
            )
            logits = context.get("logits") or []
            if len(logits) >= 2:
                lines.append(f"Raw logits: benign={logits[0]:.3f}, malignant={logits[1]:.3f}.")
            spatial = context.get("spatial_summary")
            if spatial:
                lines.append(f"Grad-CAM spatial finding: {spatial}")
            birads = context.get("birads")
            if birads:
                lines.append(f"Suggested BI-RADS: {birads}.")
    else:
        lines.append("No scan is currently loaded; answer about the platform or general concepts.")
    return "\n".join(lines)


def _openai_compatible_stream(system: str, messages: list[dict], model: str,
                              base_url: str | None, api_key_env: str) -> Iterator[str]:
    """Shared streamer for OpenAI-compatible endpoints (OpenAI and Groq)."""
    try:
        from openai import OpenAI
    except ImportError:
        yield "The OpenAI SDK isn't installed. Run: pip install openai"
        return
    try:
        kwargs = {}
        if base_url:
            kwargs["base_url"] = base_url
        kwargs["api_key"] = os.getenv(api_key_env)
        client = OpenAI(**kwargs)
        stream = client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": system}] + messages,
            max_tokens=2048, temperature=0.6, stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta
    except Exception as e:  # noqa: BLE001
        yield f"\n[LLM error: {e}]"


def _anthropic_stream(system: str, messages: list[dict], model: str) -> Iterator[str]:
    try:
        import anthropic
    except ImportError:
        yield "The Anthropic SDK isn't installed. Run: pip install anthropic"
        return
    try:
        client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
        with client.messages.stream(
            model=model, max_tokens=1024, system=system, messages=messages,
        ) as stream:
            for text in stream.text_stream:
                yield text
    except Exception as e:  # noqa: BLE001
        yield f"\n[LLM error: {e}]"


def stream_chat(
    messages: list[dict],
    context: dict | None = None,
    audience: str = "clinician",
) -> Iterator[str]:
    """
    Stream an assistant reply token-by-token.

    messages: list of {"role": "user"|"assistant", "content": str} (history,
              ending with the latest user turn).
    context:  optional dict with prediction/confidence/logits/spatial_summary/birads.
    """
    available, provider = llm_available()
    if not available:
        key = {"groq": "GROQ_API_KEY", "anthropic": "ANTHROPIC_API_KEY",
               "openai": "OPENAI_API_KEY"}.get(provider, "GROQ_API_KEY")
        yield (f"The AI assistant needs an API key. Get a free one at "
               f"console.groq.com, then set {key} in the environment and restart "
               f"the API (CHAT_PROVIDER defaults to 'groq').")
        return

    system = SYSTEM_PROMPT + "\n\n" + _context_block(context, audience)
    clean = [{"role": m["role"], "content": str(m["content"])}
             for m in messages if m.get("role") in ("user", "assistant") and m.get("content")]
    if not clean:
        clean = [{"role": "user", "content": "Hello"}]

    model = os.getenv("CHAT_MODEL", _default_model(provider))

    if provider == "anthropic":
        yield from _anthropic_stream(system, clean, model)
    elif provider == "openai":
        yield from _openai_compatible_stream(system, clean, model, None, "OPENAI_API_KEY")
    else:  # groq (default)
        yield from _openai_compatible_stream(system, clean, model, GROQ_BASE_URL, "GROQ_API_KEY")
