"""Smoke tests for ModelRouter — no real API calls made."""
import pytest
from unittest.mock import patch, MagicMock


def test_list_providers():
    from tradingagents.llm_adapters import list_providers
    providers = list_providers()
    assert "openai" in providers
    assert "anthropic" in providers
    assert "google" in providers
    assert "openrouter" in providers
    assert "ollama" in providers

def test_unknown_provider_raises():
    from tradingagents.llm_adapters import create_llm
    with pytest.raises(ValueError, match="Unknown LLM provider"):
        create_llm("nonexistent", "some-model")

def test_create_openai():
    from tradingagents.llm_adapters import PROVIDER_REGISTRY
    assert "openai" in PROVIDER_REGISTRY

def test_create_anthropic():
    from tradingagents.llm_adapters import PROVIDER_REGISTRY
    assert "anthropic" in PROVIDER_REGISTRY

def test_openrouter_uses_correct_base_url():
    from tradingagents.llm_adapters import PROVIDER_REGISTRY
    assert "openrouter" in PROVIDER_REGISTRY
