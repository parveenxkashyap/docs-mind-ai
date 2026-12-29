"""Stdlib-only unit tests for llm_providers.py."""

from __future__ import annotations

import os

import pytest

import llm_providers


def test_list_providers_includes_all_seven():
    ids = [p["id"] for p in llm_providers.list_providers()]
    assert ids == ["gemini", "groq", "openrouter", "ollama", "openai", "anthropic", "custom"]


def test_redact_secrets_masks_known_prefixes():
    sample = (
        "Failed AIzaSyD1234567890abcdef and gsk_1234567890abcdef "
        "and sk-or-v1-1234567890abcdef and sk-ant-1234567890abcdef "
        "and sk-1234567890abcdef1234"
    )
    redacted = llm_providers.redact_secrets(sample)
    assert "AIzaSyD" not in redacted
    assert "gsk_1234" not in redacted
    assert "sk-or-v1" not in redacted
    assert "sk-ant-" not in redacted
    assert "sk-12345" not in redacted
    assert redacted.count("[REDACTED]") == 5


def test_generate_text_gemini_and_no_env_mutation():
    captured = {}

    def fake_transport(url, headers, payload, method, timeout):
        captured["url"] = url
        captured["payload"] = payload
        return {"candidates": [{"content": {"parts": [{"text": "Grounded answer [1]."}]}}]}

    env_before = dict(os.environ)
    fake_key = "AIzaSyTestKey123456789012"
    out = llm_providers.generate_text(
        provider="gemini",
        model="gemini-2.5-flash",
        system_prompt="Be concise.",
        user_prompt="Hello",
        api_key=fake_key,
        transport=fake_transport,
    )
    assert out == "Grounded answer [1]."
    assert "gemini-2.5-flash:generateContent" in captured["url"]
    assert captured["payload"]["systemInstruction"]["parts"][0]["text"] == "Be concise."
    assert dict(os.environ) == env_before


@pytest.mark.parametrize(
    "provider,model,key,expected_host",
    [
        ("groq", "llama-3.3-70b-versatile", "gsk_1234567890abcdef", "api.groq.com"),
        ("openrouter", "meta-llama/llama-3.3-70b-instruct:free", "sk-or-1234567890abcdef", "openrouter.ai"),
        ("openai", "gpt-4o-mini", "sk-1234567890abcdef1234", "api.openai.com"),
    ],
)
def test_generate_text_openai_compatible(provider, model, key, expected_host):
    captured = {}

    def fake_transport(url, headers, payload, method, timeout):
        captured["url"] = url
        captured["headers"] = headers
        captured["payload"] = payload
        return {"choices": [{"message": {"content": "OK response"}}]}

    out = llm_providers.generate_text(
        provider=provider,
        model=model,
        system_prompt="Sys",
        user_prompt="User",
        api_key=key,
        transport=fake_transport,
    )
    assert out == "OK response"
    assert expected_host in captured["url"]
    assert captured["headers"]["Authorization"] == f"Bearer {key}"
    assert captured["payload"]["model"] == model


def test_generate_text_anthropic():
    captured = {}

    def fake_transport(url, headers, payload, method, timeout):
        captured["url"] = url
        captured["headers"] = headers
        return {"content": [{"type": "text", "text": "Claude answer"}]}

    out = llm_providers.generate_text(
        provider="anthropic",
        model="claude-sonnet-4-20250514",
        user_prompt="Hi",
        api_key="sk-ant-1234567890abcdef",
        transport=fake_transport,
    )
    assert out == "Claude answer"
    assert "api.anthropic.com/v1/messages" in captured["url"]
    assert captured["headers"]["anthropic-version"] == "2023-06-01"


def test_generate_text_ollama_local():
    captured = {}

    def fake_transport(url, headers, payload, method, timeout):
        captured["url"] = url
        captured["payload"] = payload
        return {"message": {"content": "Local llama reply"}}

    out = llm_providers.generate_text(
        provider="ollama",
        model="llama3.2",
        user_prompt="Hi local",
        transport=fake_transport,
    )
    assert out == "Local llama reply"
    assert captured["url"] == "http://localhost:11434/api/chat"
    assert captured["payload"]["stream"] is False


def test_validate_provider_config():
    assert llm_providers.validate_provider_config("gemini", "")["ok"] is False
    assert llm_providers.validate_provider_config("gemini", "short")["level"] == "error"
    assert llm_providers.validate_provider_config("gemini", "AIzaSyValidTestKey123456")["level"] == "ok"

    res = llm_providers.validate_provider_config(
        "ollama",
        transport=lambda url, h, p, m, t: {"models": [{"name": "llama3.2:latest"}]},
    )
    assert res["ok"] is True
    assert res["models"] == ["llama3.2:latest"]


def test_missing_api_key_raises_clean_error():
    with pytest.raises(llm_providers.LLMRequestError, match="API key"):
        llm_providers.generate_text(provider="openai", user_prompt="Hello")


def test_generate_text_custom_openai_compatible():
    captured = {}

    def fake_transport(url, headers, payload, method, timeout):
        captured["url"] = url
        captured["headers"] = headers
        captured["payload"] = payload
        return {"choices": [{"message": {"content": "Custom endpoint reply"}}]}

    out = llm_providers.generate_text(
        provider="custom",
        model="deepseek-chat",
        system_prompt="Be concise.",
        user_prompt="Hello",
        base_url="https://api.deepseek.com/v1",
        api_key="sk-custom-test-key",
        transport=fake_transport,
    )
    assert out == "Custom endpoint reply"
    assert captured["url"] == "https://api.deepseek.com/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer sk-custom-test-key"
    assert captured["payload"]["model"] == "deepseek-chat"

    # Without API key (e.g., local LM Studio / vLLM)
    captured.clear()
    out_local = llm_providers.generate_text(
        provider="custom",
        model="local-model",
        user_prompt="Hi local",
        base_url="http://localhost:1234/v1/",
        transport=fake_transport,
    )
    assert out_local == "Custom endpoint reply"
    assert captured["url"] == "http://localhost:1234/v1/chat/completions"
    assert "Authorization" not in captured["headers"]


def test_validate_provider_config_custom():
    assert llm_providers.validate_provider_config("custom", base_url="")["ok"] is False
    assert llm_providers.validate_provider_config("custom", base_url="ftp://bad")["level"] == "error"
    assert llm_providers.validate_provider_config("custom", base_url="http://localhost:1234/v1")["ok"] is True
