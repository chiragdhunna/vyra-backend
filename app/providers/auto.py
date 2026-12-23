"""The default brain: whichever free option is lightest and working right now.

Order: OpenRouter's free models (no load on this PC) -> a *small* local Ollama
model -> Gemini, only as a last resort and only when a key exists. A provider
that fails is rested for a while so conversation does not stall on it again.
"""

import logging
import time
from typing import AsyncIterator, Callable, Dict, List, Tuple

from .base import LLMProvider, Message, ProviderError
from .openrouter import DailyLimitReached

logger = logging.getLogger("vyra.auto")

_RESTING = "Every free brain is resting after an error. Try again in a minute."


class AutoProvider(LLMProvider):
    name = "auto"

    def __init__(self, builders: List[Tuple[str, Callable[[], LLMProvider]]]) -> None:
        self._builders = builders
        self._built: Dict[str, LLMProvider] = {}
        self._rest_until: Dict[str, float] = {}
        self.active = ""
        self._skipped: Dict[str, str] = {}  # why a provider could not be built

    @property
    def model(self) -> str:  # type: ignore[override]
        provider = self._built.get(self.active)
        return f"{self.active}: {provider.model}" if provider else "free (auto)"

    def _ready(self) -> List[Tuple[str, LLMProvider]]:
        ready = []
        for name, build in self._builders:
            if self._rest_until.get(name, 0) > time.monotonic():
                continue
            if name not in self._built:
                try:
                    self._built[name] = build()
                    self._skipped.pop(name, None)
                except ProviderError as exc:
                    self._skipped[name] = str(exc)
                    continue
            ready.append((name, self._built[name]))
        return ready

    def _rest(self, name: str, exc: ProviderError) -> None:
        seconds = 3600 if isinstance(exc, DailyLimitReached) else 45
        self._rest_until[name] = time.monotonic() + seconds
        logger.warning("%s failed, resting it %ss: %s", name, seconds, exc)

    def _explain(self, errors: List[str]) -> ProviderError:
        skipped = [f"{name}: {why}" for name, why in self._skipped.items()]
        return ProviderError("; ".join(skipped + errors) or _RESTING)

    async def chat(self, messages: List[Message]) -> str:
        errors = []
        for name, provider in self._ready():
            try:
                text = await provider.chat(messages)
            except ProviderError as exc:
                self._rest(name, exc)
                errors.append(f"{name}: {exc}")
                continue
            self.active = name
            return text
        raise self._explain(errors)

    async def chat_stream(self, messages: List[Message]) -> AsyncIterator[str]:
        errors = []
        for name, provider in self._ready():
            started = False
            try:
                async for delta in provider.chat_stream(messages):
                    started = True
                    self.active = name
                    yield delta
            except ProviderError as exc:
                self._rest(name, exc)
                if started:
                    raise
                errors.append(f"{name}: {exc}")
                continue
            if started:
                return
        raise self._explain(errors)

    async def aclose(self) -> None:
        for provider in self._built.values():
            await provider.aclose()
