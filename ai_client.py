"""Configurable AI fallback client supporting Anthropic and OpenAI-compatible APIs."""

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

import httpx
from anthropic import Anthropic

ProviderType = Literal["auto", "anthropic", "openai"]

SYSTEM_PROMPT = (
    "You moderate messages sent to an Indian coaching institute student bot.\n"
    "Classify the message:\n"
    "- label 1: genuine student question or request (reply needed, even if badly spelled or in Hinglish).\n"
    "- label 0: abusive, profanity, spam, promotional ads, links, or gibberish (no reply).\n"
    'Output ONLY a single raw JSON object with no explanation or markdown: {"label": 0 or 1, "confident": true or false}.'
)

DEFAULT_MODELS: list[str] = [
    "claude-haiku-5-5",
    "claude-sonnet-4-5",
    "gpt-4o-mini",
    "gpt-4.1-mini",
    "gemini-2.5-flash",
    "llama-3.3-70b-versatile",
]


@dataclass
class AIConfig:
    """Runtime configuration for the AI uncertainty fallback."""

    provider: ProviderType = "auto"
    base_url: str = ""
    model: str = "claude-haiku-5-5"
    api_key: str = ""


@dataclass
class AIResult:
    """AI classification verdict together with optional token usage metadata."""

    label: int
    confident: bool
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


def load_initial_ai_config(config_path: Path) -> AIConfig:
    """Build initial AI config from ai_config.json (if present) and environment variables."""
    provider: ProviderType = os.getenv("AI_PROVIDER", "auto").strip().lower() or "auto"  # type: ignore[assignment]
    if provider not in ("auto", "anthropic", "openai"):
        provider = "auto"

    base_url = (os.getenv("AI_BASE_URL") or os.getenv("ANTHROPIC_BASE_URL") or "").strip()
    model = (os.getenv("AI_MODEL") or "claude-haiku-5-5").strip()
    api_key = (os.getenv("AI_API_KEY") or os.getenv("ANTHROPIC_API_KEY") or "").strip()

    if config_path.exists():
        try:
            saved = json.loads(config_path.read_text(encoding="utf-8"))
            if saved.get("provider") in ("auto", "anthropic", "openai"):
                provider = saved["provider"]
            if isinstance(saved.get("base_url"), str):
                base_url = saved["base_url"].strip()
            if isinstance(saved.get("model"), str) and saved["model"].strip():
                model = saved["model"].strip()
            if isinstance(saved.get("api_key"), str) and saved["api_key"].strip():
                api_key = saved["api_key"].strip()
        except Exception:
            pass

    return AIConfig(provider=provider, base_url=base_url, model=model, api_key=api_key)


def save_ai_config_file(config: AIConfig, config_path: Path) -> None:
    """Persist all AI settings (provider, base_url, model, api_key) to disk."""
    payload = {
        "provider": config.provider,
        "base_url": config.base_url,
        "model": config.model,
        "api_key": config.api_key,
    }
    tmp_path = config_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_path, config_path)


def resolve_provider(provider: ProviderType, base_url: str) -> Literal["anthropic", "openai"]:
    """Determine which wire protocol to use from explicit provider or base URL."""
    if provider in ("anthropic", "openai"):
        return provider
    url_lower = base_url.strip().lower()
    if not url_lower or "anthropic" in url_lower:
        return "anthropic"
    return "openai"


def _is_local_url(base_url: str) -> bool:
    """Return True if base_url targets localhost/loopback (e.g. Ollama, LM Studio)."""
    if not base_url:
        return False
    host = (urlparse(base_url).hostname or "").lower()
    return host in ("localhost", "127.0.0.1", "::1")


def extract_json_object(raw_text: str) -> dict:
    """Parse a JSON object from an LLM response, handling fences or surrounding prose."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.IGNORECASE | re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    candidates: list[dict] = []
    for idx, ch in enumerate(cleaned):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(cleaned[idx:])
            if isinstance(obj, dict):
                candidates.append(obj)
        except json.JSONDecodeError:
            continue

    for obj in reversed(candidates):
        if "label" in obj:
            return obj
    if candidates:
        return candidates[-1]

    snippet = cleaned[:160].replace("\n", " ")
    raise ValueError(f"Could not parse JSON object from AI response: {snippet!r}")


def _validate_verdict(data: dict) -> tuple[int, bool]:
    """Validate and extract (label, confident) from parsed AI JSON."""
    label = data.get("label")
    confident = data.get("confident")

    if isinstance(label, bool) or label not in (0, 1):
        raise ValueError(f"Invalid AI label: {label!r}")
    if not isinstance(confident, bool):
        raise ValueError(f"Invalid AI confident flag: {confident!r}")

    return int(label), confident


def _safe_int(value: object) -> int:
    """Convert an optional numeric usage field safely to a non-negative int."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return max(0, int(value))
    return 0


def classify_with_ai_detailed(raw_text: str, config: AIConfig) -> AIResult:
    """Call the configured AI model and return label, confidence, and token usage."""
    if not config.model.strip():
        raise RuntimeError("AI model is not configured.")

    effective = resolve_provider(config.provider, config.base_url)

    if effective == "anthropic":
        if not config.api_key:
            raise RuntimeError("ANTHROPIC_API_KEY / AI API key is not configured.")

        kwargs: dict = {"api_key": config.api_key, "timeout": 30.0}
        if config.base_url:
            kwargs["base_url"] = config.base_url.rstrip("/")

        client = Anthropic(**kwargs)
        message = client.messages.create(
            model=config.model,
            max_tokens=512,
            temperature=0,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": raw_text}],
        )
        text_blocks = [block.text for block in message.content if getattr(block, "type", None) == "text"]
        if not text_blocks:
            raise ValueError("Empty response from Anthropic API.")
        label, confident = _validate_verdict(extract_json_object("".join(text_blocks)))
        usage_obj = getattr(message, "usage", None)
        in_tok = _safe_int(getattr(usage_obj, "input_tokens", 0))
        out_tok = _safe_int(getattr(usage_obj, "output_tokens", 0))
        return AIResult(
            label=label,
            confident=confident,
            input_tokens=in_tok,
            output_tokens=out_tok,
            total_tokens=in_tok + out_tok,
        )

    # OpenAI-compatible /chat/completions protocol (OpenAI, OpenRouter, Ollama, Groq, etc.)
    base = config.base_url.strip().rstrip("/")
    if not base:
        base = "https://api.openai.com/v1"
    if not config.api_key and not _is_local_url(base):
        raise RuntimeError("AI API key is required for non-local OpenAI-compatible endpoints.")

    endpoint = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if config.api_key:
        headers["Authorization"] = f"Bearer {config.api_key}"

    payload = {
        "model": config.model,
        "temperature": 0,
        "max_tokens": 512,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": raw_text},
        ],
    }

    with httpx.Client(timeout=30.0) as client:
        for attempt in range(2):
            resp = client.post(endpoint, headers=headers, json=payload)
            if resp.status_code in (429, 503) and attempt == 0:
                retry_after = resp.headers.get("Retry-After", "")
                try:
                    delay = min(max(float(retry_after), 0.5), 2.5)
                except ValueError:
                    delay = 1.5
                time.sleep(delay)
                continue
            resp.raise_for_status()
            body = resp.json()
            break

    choices = body.get("choices") or []
    if not choices:
        raise ValueError("Empty choices returned by OpenAI-compatible API.")
    msg = choices[0].get("message", {}) or {}
    raw_content = msg.get("content")
    if isinstance(raw_content, list):
        content = "".join(
            part.get("text", "") for part in raw_content if isinstance(part, dict)
        )
    elif isinstance(raw_content, str):
        content = raw_content
    else:
        content = ""

    if not content.strip():
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        if isinstance(reasoning, str):
            content = reasoning

    if not content.strip():
        raise ValueError("Empty message content returned by OpenAI-compatible API.")

    label, confident = _validate_verdict(extract_json_object(content))
    usage_dict = body.get("usage") if isinstance(body.get("usage"), dict) else {}
    in_tok = _safe_int(usage_dict.get("prompt_tokens") or usage_dict.get("input_tokens"))
    out_tok = _safe_int(usage_dict.get("completion_tokens") or usage_dict.get("output_tokens"))
    total_tok = _safe_int(usage_dict.get("total_tokens")) or (in_tok + out_tok)
    return AIResult(
        label=label,
        confident=confident,
        input_tokens=in_tok,
        output_tokens=out_tok,
        total_tokens=total_tok,
    )


def classify_with_ai(raw_text: str, config: AIConfig) -> tuple[int, bool]:
    """Call the configured AI model and return (label, confident)."""
    result = classify_with_ai_detailed(raw_text, config)
    return result.label, result.confident


def fetch_available_models(provider: ProviderType, base_url: str, api_key: str) -> list[str]:
    """Query the configured endpoint for available model IDs."""
    effective = resolve_provider(provider, base_url)
    base = base_url.strip().rstrip("/")

    if effective == "anthropic":
        if not api_key:
            raise RuntimeError("API key is required to list Anthropic models.")
        root = base or "https://api.anthropic.com"
        endpoint = root if root.endswith("/v1/models") else f"{root}/v1/models"
        headers = {
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        }
        with httpx.Client(timeout=10.0) as client:
            resp = client.get(endpoint, headers=headers)
            resp.raise_for_status()
            data = resp.json().get("data", [])
        return sorted({item["id"] for item in data if isinstance(item, dict) and item.get("id")})

    if not base:
        base = "https://api.openai.com/v1"
    if not api_key and not _is_local_url(base):
        raise RuntimeError("API key is required to list models from this endpoint.")

    # Strip /chat/completions if user pasted the full completions URL.
    if base.endswith("/chat/completions"):
        base = base[: -len("/chat/completions")]
    endpoint = base if base.endswith("/models") else f"{base}/models"
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    with httpx.Client(timeout=10.0) as client:
        resp = client.get(endpoint, headers=headers)
        resp.raise_for_status()
        body = resp.json()

    items = body.get("data") or body.get("models") or []
    models: list[str] = []
    for item in items:
        if isinstance(item, dict):
            model_id = item.get("id") or item.get("name")
            if isinstance(model_id, str) and model_id.strip():
                models.append(model_id.strip())
    return sorted(set(models))
