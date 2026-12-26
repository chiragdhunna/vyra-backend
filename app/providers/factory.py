"""Builds the configured LLM provider from settings (the `.env` switch)."""

import logging
from typing import Optional

from ..config import Settings, get_settings
from ..local_ai import get_local_ai
from .auto import AutoProvider
from .base import LLMProvider, ProviderError
from .echo import EchoProvider
from .gemini import GeminiProvider
from .local import LocalProvider
from .ollama import OllamaProvider
from .openai_compat import OpenAICompatProvider
from .openrouter import OpenRouterProvider

logger = logging.getLogger("vyra.providers")

_provider: Optional[LLMProvider] = None


def build_provider(settings: Settings, kind: str = "") -> LLMProvider:
    kind = kind or settings.ai_provider.strip().lower()
    if kind == "auto":
        order = ["openrouter", "local", "ollama"]
        if settings.gemini_fallback and settings.gemini_api_key:
            order.append("gemini")
        return AutoProvider(
            [(name, lambda name=name: build_provider(settings, name)) for name in order]
        )
    if kind == "openrouter":
        return OpenRouterProvider(
            api_key=settings.openrouter_api_key,
            model=settings.openrouter_model,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
        )
    if kind == "local":
        ai = get_local_ai(settings)
        if ai is None:
            raise ProviderError("no local model is installed")
        return LocalProvider(
            ai, temperature=settings.llm_temperature, max_tokens=settings.llm_max_tokens
        )
    if kind == "ollama":
        return OllamaProvider(
            host=settings.ollama_host,
            model=settings.ollama_model,
            temperature=settings.llm_temperature,
            timeout=settings.llm_timeout_seconds,
            num_ctx=settings.ollama_num_ctx,
            num_thread=settings.ollama_num_thread,
            keep_alive=settings.ollama_keep_alive,
            max_tokens=settings.llm_max_tokens,
        )
    if kind == "gemini":
        return GeminiProvider(
            api_key=settings.gemini_api_key,
            model=settings.gemini_model,
            base_url=settings.gemini_base_url,
            temperature=settings.llm_temperature,
            timeout=settings.llm_timeout_seconds,
        )
    if kind == "openai":
        return OpenAICompatProvider(
            api_key=settings.openai_api_key,
            model=settings.openai_model,
            base_url=settings.openai_base_url,
            temperature=settings.llm_temperature,
            timeout=settings.llm_timeout_seconds,
        )
    if kind == "echo":
        return EchoProvider()
    raise ProviderError(
        f"Unknown AI_PROVIDER '{settings.ai_provider}'. "
        "Use one of: auto, openrouter, local, ollama, gemini, openai, echo."
    )


def get_llm_provider() -> LLMProvider:
    """Singleton accessor used by routes and realtime sessions."""
    global _provider
    if _provider is None:
        _provider = build_provider(get_settings())
        logger.info(
            "LLM provider ready: %s (%s)", _provider.name, _provider.model
        )
    return _provider


def reset_provider_cache() -> None:
    """Used by tests (and future hot-reload) to rebuild the provider."""
    global _provider
    _provider = None
