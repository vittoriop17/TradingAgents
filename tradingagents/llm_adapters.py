"""
ModelRouter — resolves (provider, model_name) → LangChain chat model instance.
Add new providers here without touching any other file.
"""
from __future__ import annotations
import os
from typing import Any


PROVIDER_REGISTRY: dict[str, Any] = {}  # populated below


def _register(key: str):
    def decorator(fn):
        PROVIDER_REGISTRY[key] = fn
        return fn
    return decorator


@_register("openai")
def _openai(model: str, base_url: str | None = None, **kw):
    from langchain_openai import ChatOpenAI
    kwargs = {"model": model, **kw}
    if base_url:
        kwargs["base_url"] = base_url
    return ChatOpenAI(**kwargs)


@_register("anthropic")
def _anthropic(model: str, base_url: str | None = None, **kw):
    from langchain_anthropic import ChatAnthropic
    kwargs = {"model": model, **kw}
    if base_url:
        kwargs["base_url"] = base_url
    return ChatAnthropic(**kwargs)


@_register("google")
def _google(model: str, **kw):
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(model=model, **kw)


@_register("openrouter")
def _openrouter(model: str, **kw):
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(
        model=model,
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ.get("OPENROUTER_API_KEY", ""),
        **kw,
    )


@_register("ollama")
def _ollama(model: str, base_url: str | None = None, **kw):
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(
        model=model,
        base_url=base_url or "http://localhost:11434/v1",
        api_key="ollama",
        **kw,
    )


@_register("xai")
def _xai(model: str, **kw):
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(
        model=model,
        base_url="https://api.x.ai/v1",
        api_key=os.environ.get("XAI_API_KEY", ""),
        **kw,
    )


@_register("mistral")
def _mistral(model: str, **kw):
    from langchain_mistralai import ChatMistralAI
    return ChatMistralAI(model=model, **kw)


@_register("groq")
def _groq(model: str, **kw):
    from langchain_groq import ChatGroq
    return ChatGroq(model=model, **kw)


def create_llm(provider: str, model: str, base_url: str | None = None, **kw):
    """
    Create a LangChain chat model for the given provider + model.

    Args:
        provider: one of the registered provider keys (e.g. "openai", "anthropic")
        model: model name string (e.g. "claude-sonnet-4-6", "gpt-4o")
        base_url: optional override (used by openai/anthropic/ollama)
        **kw: extra kwargs forwarded to the LangChain constructor

    Raises:
        ValueError: if provider is not registered
    """
    provider = provider.lower().strip()
    if provider not in PROVIDER_REGISTRY:
        supported = ", ".join(sorted(PROVIDER_REGISTRY.keys()))
        raise ValueError(
            f"Unknown LLM provider '{provider}'. Supported: {supported}"
        )
    factory = PROVIDER_REGISTRY[provider]
    import inspect
    sig = inspect.signature(factory)
    if "base_url" in sig.parameters:
        return factory(model=model, base_url=base_url, **kw)
    return factory(model=model, **kw)


def list_providers() -> list[str]:
    """Return all registered provider keys."""
    return sorted(PROVIDER_REGISTRY.keys())
