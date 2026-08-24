import pytest

from models.provider import LLMProvider


def _config():
    return {
        "providers": {
            "deepseek": {
                "base_url": "https://api.deepseek.com/v1",
                "api_key": "${DEEPSEEK_API_KEY}",
                "models": {"default": "deepseek-chat"},
            },
            "openai": {
                "api_key": "${OPENAI_API_KEY}",
                "models": {"default": "gpt-4o"},
            },
        },
        "role_model_mapping": {
            "candidate": {"provider": "deepseek", "model": "deepseek-chat"}
        },
    }


def test_only_requires_the_provider_key_in_use(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    provider = LLMProvider(_config())

    assert provider._resolve_role("candidate") == ("deepseek", "deepseek-chat")


def test_fails_clearly_when_no_provider_key_exists(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(EnvironmentError, match="No configured LLM provider"):
        LLMProvider(_config())

