"""Unified stdlib-only multi-LLM provider layer for DocMind.

Supports:
- Google Gemini (free tier)
- Groq (free tier, OpenAI-compatible API)
- OpenRouter (free models, OpenAI-compatible API)
- Ollama (local 100% free, http://localhost:11434)
- OpenAI
- Anthropic
- Custom (OpenAI-compatible: LM Studio, vLLM, DeepSeek, Together, Mistral, etc.)

Never mutates ``os.environ`` with user-supplied API keys. Uses only Python
stdlib (``urllib.request``) so unit tests run with ``pytest`` alone.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Any, Callable
import urllib.error
import urllib.parse
import urllib.request


DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"

_SECRET_PATTERNS = (
    re.compile(r"AIza[0-9A-Za-z_\-]{10,}"),
    re.compile(r"sk-ant-[0-9A-Za-z_\-]{10,}"),
    re.compile(r"sk-or-[0-9A-Za-z_\-]{10,}"),
    re.compile(r"sk-[0-9A-Za-z_\-]{16,}"),
    re.compile(r"gsk_[0-9A-Za-z_\-]{10,}"),
)

TransportFn = Callable[[str, dict[str, str], dict[str, Any] | None, str, float], dict[str, Any]]


@dataclass(frozen=True)
class ModelOption:
    id: str
    label: str
    free_tier: bool = False


@dataclass(frozen=True)
class ProviderSpec:
    id: str
    label: str
    short_label: str
    auth_type: str  # "api_key" | "local"
    free_tier: bool
    key_prefix_hint: str
    default_base_url: str | None
    models: tuple[ModelOption, ...]
    default_model: str
    browser_direct: bool = True
    browser_note: str = ""
    docs_url: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "short_label": self.short_label,
            "auth_type": self.auth_type,
            "free_tier": self.free_tier,
            "key_prefix_hint": self.key_prefix_hint,
            "default_base_url": self.default_base_url,
            "default_model": self.default_model,
            "browser_direct": self.browser_direct,
            "browser_note": self.browser_note,
            "docs_url": self.docs_url,
            "models": [
                {"id": m.id, "label": m.label, "free_tier": m.free_tier}
                for m in self.models
            ],
        }


PROVIDERS: dict[str, ProviderSpec] = {
    "gemini": ProviderSpec(
        id="gemini",
        label="Google Gemini",
        short_label="Gemini",
        auth_type="api_key",
        free_tier=True,
        key_prefix_hint="AIza...",
        default_base_url="https://generativelanguage.googleapis.com/v1beta",
        default_model="gemini-2.5-flash",
        models=(
            ModelOption("gemini-2.5-flash", "2.5 Flash", free_tier=True),
            ModelOption("gemini-2.5-flash-lite", "2.5 Flash Lite", free_tier=True),
            ModelOption("gemini-2.5-pro", "2.5 Pro", free_tier=True),
            ModelOption("gemini-3-flash-preview", "3 Flash Preview", free_tier=True),
        ),
        browser_direct=True,
        docs_url="https://aistudio.google.com/apikey",
    ),
    "groq": ProviderSpec(
        id="groq",
        label="Groq",
        short_label="Groq",
        auth_type="api_key",
        free_tier=True,
        key_prefix_hint="gsk_...",
        default_base_url="https://api.groq.com/openai/v1",
        default_model="llama-3.3-70b-versatile",
        models=(
            ModelOption("llama-3.3-70b-versatile", "Llama 3.3 70B", free_tier=True),
            ModelOption("llama-3.1-8b-instant", "Llama 3.1 8B Instant", free_tier=True),
            ModelOption("mixtral-8x7b-32768", "Mixtral 8x7B", free_tier=True),
            ModelOption("gemma2-9b-it", "Gemma 2 9B", free_tier=True),
        ),
        browser_direct=True,
        docs_url="https://console.groq.com/keys",
    ),
    "openrouter": ProviderSpec(
        id="openrouter",
        label="OpenRouter",
        short_label="OpenRouter",
        auth_type="api_key",
        free_tier=True,
        key_prefix_hint="sk-or-...",
        default_base_url="https://openrouter.ai/api/v1",
        default_model="meta-llama/llama-3.3-70b-instruct:free",
        models=(
            ModelOption("meta-llama/llama-3.3-70b-instruct:free", "Llama 3.3 70B (Free)", free_tier=True),
            ModelOption("google/gemini-2.0-flash-exp:free", "Gemini 2.0 Flash (Free)", free_tier=True),
            ModelOption("deepseek/deepseek-r1:free", "DeepSeek R1 (Free)", free_tier=True),
            ModelOption("qwen/qwen-2.5-72b-instruct:free", "Qwen 2.5 72B (Free)", free_tier=True),
        ),
        browser_direct=True,
        docs_url="https://openrouter.ai/keys",
    ),
    "ollama": ProviderSpec(
        id="ollama",
        label="Ollama (Local)",
        short_label="Ollama",
        auth_type="local",
        free_tier=True,
        key_prefix_hint="",
        default_base_url=DEFAULT_OLLAMA_BASE_URL,
        default_model="llama3.2",
        models=(
            ModelOption("llama3.2", "Llama 3.2", free_tier=True),
            ModelOption("qwen2.5:7b", "Qwen 2.5 7B", free_tier=True),
            ModelOption("mistral", "Mistral 7B", free_tier=True),
            ModelOption("gemma2", "Gemma 2", free_tier=True),
        ),
        browser_direct=True,
        browser_note="Requires local Ollama running with CORS enabled.",
        docs_url="https://ollama.com/download",
    ),
    "openai": ProviderSpec(
        id="openai",
        label="OpenAI",
        short_label="OpenAI",
        auth_type="api_key",
        free_tier=False,
        key_prefix_hint="sk-...",
        default_base_url="https://api.openai.com/v1",
        default_model="gpt-4o-mini",
        models=(
            ModelOption("gpt-4o-mini", "GPT-4o mini", free_tier=False),
            ModelOption("gpt-4o", "GPT-4o", free_tier=False),
            ModelOption("o3-mini", "o3-mini", free_tier=False),
        ),
        browser_direct=True,
        docs_url="https://platform.openai.com/api-keys",
    ),
    "anthropic": ProviderSpec(
        id="anthropic",
        label="Anthropic",
        short_label="Anthropic",
        auth_type="api_key",
        free_tier=False,
        key_prefix_hint="sk-ant-...",
        default_base_url="https://api.anthropic.com/v1",
        default_model="claude-sonnet-4-20250514",
        models=(
            ModelOption("claude-sonnet-4-20250514", "Claude Sonnet 4", free_tier=False),
            ModelOption("claude-3-5-haiku-latest", "Claude 3.5 Haiku", free_tier=False),
            ModelOption("claude-3-5-sonnet-latest", "Claude 3.5 Sonnet", free_tier=False),
        ),
        browser_direct=False,
        browser_note="Anthropic API blocks direct browser CORS requests; run the local FastAPI backend (`uvicorn server:app`) to use Anthropic keys.",
        docs_url="https://console.anthropic.com/settings/keys",
    ),
    "custom": ProviderSpec(
        id="custom",
        label="Custom (OpenAI-Compatible)",
        short_label="Custom",
        auth_type="custom",
        free_tier=False,
        key_prefix_hint="Optional API key",
        default_base_url="",
        default_model="",
        models=(
            ModelOption("custom-model", "Custom model", free_tier=False),
        ),
        browser_direct=True,
        browser_note="Connect any OpenAI-compatible endpoint (LM Studio, vLLM, DeepSeek, Together, Mistral, etc.).",
        docs_url="",
    ),
}


class LLMRequestError(RuntimeError):
    """Sanitized error raised when an LLM provider request fails."""

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(redact_secrets(message))
        self.status_code = status_code


def redact_secrets(text: str) -> str:
    """Redact common LLM API key patterns from any message or log string."""
    cleaned = str(text or "")
    for pattern in _SECRET_PATTERNS:
        cleaned = pattern.sub("[REDACTED]", cleaned)
    return cleaned


def get_provider(provider_id: str) -> ProviderSpec:
    """Return the ProviderSpec for a normalized provider identifier."""
    pid = (provider_id or "").strip().lower()
    if pid not in PROVIDERS:
        raise ValueError(f"Unsupported provider '{provider_id}'. Choose one of: {', '.join(PROVIDERS)}.")
    return PROVIDERS[pid]


def list_providers() -> list[dict[str, Any]]:
    """Return JSON-serializable catalog of all supported providers and models."""
    return [spec.to_dict() for spec in PROVIDERS.values()]


def _default_transport(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any] | None,
    method: str = "POST",
    timeout: float = 60.0,
) -> dict[str, Any]:
    data = None
    req_headers = dict(headers)
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")

    request = urllib.request.Request(url=url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8", errors="replace")
            return json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="replace")
        except Exception:
            pass
        detail = _extract_error_detail(body) or exc.reason or f"HTTP {exc.code}"
        raise LLMRequestError(f"Provider returned HTTP {exc.code}: {detail}", status_code=exc.code) from None
    except urllib.error.URLError as exc:
        raise LLMRequestError(f"Could not reach provider endpoint: {exc.reason}") from None
    except TimeoutError:
        raise LLMRequestError("Provider request timed out.") from None
    except json.JSONDecodeError:
        raise LLMRequestError("Provider returned a non-JSON response.") from None


def _extract_error_detail(body: str) -> str:
    raw = (body or "").strip()
    if not raw:
        return ""
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            err = parsed.get("error")
            if isinstance(err, dict):
                return str(err.get("message") or err.get("status") or "")
            if isinstance(err, str):
                return err
            if "message" in parsed:
                return str(parsed["message"])
    except (ValueError, TypeError):
        pass
    return raw[:240]


def _normalize_base_url(base_url: str | None, fallback: str) -> str:
    url = (base_url or fallback).strip().rstrip("/")
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise LLMRequestError("Base URL must start with http:// or https://.")
    return url


def _require_api_key(spec: ProviderSpec, api_key: str | None) -> str:
    if spec.id == "custom":
        clean_base = (base_url or "").strip()
        if not clean_base:
            return {
                "ok": False,
                "level": "info",
                "message": "Enter an OpenAI-compatible Base URL (e.g. http://localhost:1234/v1).",
            }
        try:
            _normalize_base_url(clean_base, clean_base)
        except LLMRequestError as exc:
            return {
                "ok": False,
                "level": "error",
                "message": str(exc),
            }
        return {
            "ok": True,
            "level": "ok",
            "message": "Custom endpoint saved for this session.",
        }

    key = (api_key or "").strip()
    if not key:
        raise LLMRequestError(f"Add your {spec.label} API key to run live queries.")
    return key


def _extract_openai_text(data: dict[str, Any]) -> str:
    choices = data.get("choices")
    if isinstance(choices, list) and choices:
        msg = choices[0].get("message") if isinstance(choices[0], dict) else None
        if isinstance(msg, dict):
            content = msg.get("content")
            if isinstance(content, str):
                return content.strip()
            if isinstance(content, list):
                parts = [str(p.get("text", "")) for p in content if isinstance(p, dict)]
                return "\n".join(p for p in parts if p).strip()
    raise LLMRequestError("Unexpected response format from OpenAI-compatible provider.")


def _extract_gemini_text(data: dict[str, Any]) -> str:
    candidates = data.get("candidates")
    if isinstance(candidates, list) and candidates:
        content = candidates[0].get("content") if isinstance(candidates[0], dict) else None
        if isinstance(content, dict):
            parts = content.get("parts")
            if isinstance(parts, list):
                texts = [str(p.get("text", "")) for p in parts if isinstance(p, dict) and p.get("text")]
                if texts:
                    return "\n".join(texts).strip()
    raise LLMRequestError("Unexpected response format from Gemini.")


def _extract_anthropic_text(data: dict[str, Any]) -> str:
    content = data.get("content")
    if isinstance(content, list):
        texts = [str(block.get("text", "")) for block in content if isinstance(block, dict) and block.get("type") == "text"]
        if texts:
            return "\n".join(texts).strip()
    raise LLMRequestError("Unexpected response format from Anthropic.")


def _extract_ollama_text(data: dict[str, Any]) -> str:
    message = data.get("message")
    if isinstance(message, dict) and isinstance(message.get("content"), str):
        return message["content"].strip()
    if isinstance(data.get("response"), str):
        return data["response"].strip()
    raise LLMRequestError("Unexpected response format from Ollama.")


def generate_text(
    *,
    provider: str,
    model: str | None = None,
    system_prompt: str = "",
    user_prompt: str,
    api_key: str | None = None,
    base_url: str | None = None,
    temperature: float = 0.2,
    max_tokens: int = 2048,
    timeout: float = 60.0,
    transport: TransportFn | None = None,
) -> str:
    """Invoke the selected LLM provider and return the generated text.

    Passes credentials strictly per call; never touches ``os.environ``.
    """
    spec = get_provider(provider)
    selected_model = (model or spec.default_model).strip() or spec.default_model
    send = transport or _default_transport

    if spec.id == "gemini":
        key = _require_api_key(spec, api_key)
        root = _normalize_base_url(base_url, spec.default_base_url or "")
        url = f"{root}/models/{urllib.parse.quote(selected_model, safe='-._')}:generateContent?key={urllib.parse.quote(key, safe='')}"
        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
            },
        }
        if system_prompt.strip():
            payload["systemInstruction"] = {"parts": [{"text": system_prompt.strip()}]}
        data = send(url, {"Content-Type": "application/json"}, payload, "POST", timeout)
        return _extract_gemini_text(data)

    if spec.id in {"groq", "openrouter", "openai"}:
        key = _require_api_key(spec, api_key)
        root = _normalize_base_url(base_url, spec.default_base_url or "")
        url = f"{root}/chat/completions"
        messages: list[dict[str, str]] = []
        if system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt.strip()})
        messages.append({"role": "user", "content": user_prompt})
        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        }
        if spec.id == "openrouter":
            headers["HTTP-Referer"] = "https://parveenxkashyap.github.io/docs-mind-ai/"
            headers["X-Title"] = "DocMind"
        payload = {
            "model": selected_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        data = send(url, headers, payload, "POST", timeout)
        return _extract_openai_text(data)

    if spec.id == "anthropic":
        key = _require_api_key(spec, api_key)
        root = _normalize_base_url(base_url, spec.default_base_url or "")
        url = f"{root}/messages"
        headers = {
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        payload = {
            "model": selected_model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        if system_prompt.strip():
            payload["system"] = system_prompt.strip()
        data = send(url, headers, payload, "POST", timeout)
        return _extract_anthropic_text(data)

    if spec.id == "ollama":
        root = _normalize_base_url(base_url, DEFAULT_OLLAMA_BASE_URL)
        url = f"{root}/api/chat"
        messages = []
        if system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt.strip()})
        messages.append({"role": "user", "content": user_prompt})
        payload = {
            "model": selected_model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        data = send(url, {"Content-Type": "application/json"}, payload, "POST", timeout)
        return _extract_ollama_text(data)

    if spec.id == "custom":
        clean_base = (base_url or "").strip()
        if not clean_base:
            raise LLMRequestError("Enter a Base URL for your Custom OpenAI-compatible endpoint.")
        root = _normalize_base_url(clean_base, clean_base)
        if not (model or "").strip():
            raise LLMRequestError("Enter a Model ID for your Custom OpenAI-compatible endpoint.")
        url = f"{root}/chat/completions"
        messages = []
        if system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt.strip()})
        messages.append({"role": "user", "content": user_prompt})
        headers = {"Content-Type": "application/json"}
        clean_key = (api_key or "").strip()
        if clean_key:
            headers["Authorization"] = f"Bearer {clean_key}"
        payload = {
            "model": model.strip(),
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        data = send(url, headers, payload, "POST", timeout)
        return _extract_openai_text(data)

    raise ValueError(f"Unsupported provider '{provider}'.")


def check_ollama_models(
    base_url: str | None = None,
    *,
    timeout: float = 4.0,
    transport: TransportFn | None = None,
) -> list[str]:
    """Query a local Ollama server's /api/tags endpoint for installed models."""
    root = _normalize_base_url(base_url, DEFAULT_OLLAMA_BASE_URL)
    send = transport or _default_transport
    data = send(f"{root}/api/tags", {}, None, "GET", timeout)
    models = data.get("models")
    if not isinstance(models, list):
        return []
    names: list[str] = []
    for item in models:
        if isinstance(item, dict) and item.get("name"):
            names.append(str(item["name"]))
    return names


def validate_provider_config(
    provider: str,
    api_key: str | None = None,
    base_url: str | None = None,
    *,
    transport: TransportFn | None = None,
) -> dict[str, Any]:
    """Validate provider credentials/URL without mutating ``os.environ``."""
    spec = get_provider(provider)
    if spec.id == "ollama":
        root = _normalize_base_url(base_url, DEFAULT_OLLAMA_BASE_URL)
        try:
            installed = check_ollama_models(root, transport=transport)
            if installed:
                return {
                    "ok": True,
                    "level": "ok",
                    "message": f"Connected to Ollama ({len(installed)} local model{'s' if len(installed) != 1 else ''}).",
                    "models": installed,
                }
            return {
                "ok": True,
                "level": "warn",
                "message": "Connected to Ollama, but no models are pulled yet.",
                "models": [],
            }
        except LLMRequestError as exc:
            return {
                "ok": False,
                "level": "error",
                "message": redact_secrets(str(exc)),
                "models": [],
            }

    if spec.id == "custom":
        clean_base = (base_url or "").strip()
        if not clean_base:
            return {
                "ok": False,
                "level": "info",
                "message": "Enter an OpenAI-compatible Base URL (e.g. http://localhost:1234/v1).",
            }
        try:
            _normalize_base_url(clean_base, clean_base)
        except LLMRequestError as exc:
            return {
                "ok": False,
                "level": "error",
                "message": str(exc),
            }
        return {
            "ok": True,
            "level": "ok",
            "message": "Custom endpoint saved for this session.",
        }

    key = (api_key or "").strip()
    if not key:
        return {
            "ok": False,
            "level": "info",
            "message": f"Add a {spec.label} API key for live queries.",
        }
    if len(key) < 16:
        return {
            "ok": False,
            "level": "error",
            "message": f"{spec.label} API key looks too short.",
        }
    if spec.key_prefix_hint:
        prefix = spec.key_prefix_hint.rstrip(".")
        if prefix and not key.startswith(prefix):
            return {
                "ok": True,
                "level": "warn",
                "message": f"Key saved for session. Note: {spec.label} keys usually start with '{prefix}'.",
            }
    return {
        "ok": True,
        "level": "ok",
        "message": f"{spec.label} key saved for this session.",
    }
