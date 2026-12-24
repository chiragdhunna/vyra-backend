"""The default brain: whichever free option is lightest and working right now.

Order: OpenRouter's free models (no load on this PC) -> a *small* local Ollama
model -> Gemini, only as a last resort and only when a key exists. A provider
that fails is rested for a while so conversation does not stall on it again.
"""

import asyncio
import logging
import time
from typing import AsyncIterator, Callable, Dict, List, Optional, Tuple

from .base import UNSEEN, LLMProvider, Message, ProviderError, has_image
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

    @property
    def can_see(self) -> bool:  # type: ignore[override]
        return any(provider.can_see for _, provider in self._ready())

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

    async def _look(self, messages: List[Message]) -> Optional[str]:
        # Gemini first: its free tier looks far more reliably. It only exists
        # when someone has added a key.
        for name, provider in sorted(self._ready(), key=lambda p: p[0] != "gemini"):
            if not provider.can_see:
                continue
            try:
                text = await asyncio.wait_for(provider.look(messages), timeout=10)
            except asyncio.TimeoutError:
                continue
            except ProviderError as exc:
                self._rest(name, exc)
                continue
            if text:
                self.active = name
                return text
        return None

    async def chat(self, messages: List[Message]) -> str:
        if has_image(messages):
            text = await self._look(messages)
            if text:
                return text
            # Nobody could look just now, so answer the words, and say so.
            messages = [
                {k: v for k, v in m.items() if k not in ("image", "look", "admit")}
                | ({"content": f"{m['content']}\n{UNSEEN}"} if m.get("admit") else {})
                for m in messages
            ]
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
