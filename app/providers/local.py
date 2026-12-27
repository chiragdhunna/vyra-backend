"""Talking with the small model on this PC: private, free and unlimited."""

import re
from typing import AsyncIterator, List

from ..local_ai import LocalAi, LocalAiError
from .base import LLMProvider, Message, ProviderError, wire_messages

_THOUGHTS = re.compile(r"<think>.*?(?:</think>|$)", re.DOTALL)


class LocalProvider(LLMProvider):
    name = "local"

    def __init__(self, ai: LocalAi, temperature: float, max_tokens: int) -> None:
        self._ai = ai
        self.model = ai.model
        self._temperature = min(temperature, 0.8)  # small models ramble sooner
        self._max_tokens = max_tokens

    async def chat(self, messages: List[Message]) -> str:
        try:
            text = await self._ai.complete(
                wire_messages(messages, compact=True),
                max_tokens=self._max_tokens,
                temperature=self._temperature,
                slot=1,
            )
        except LocalAiError as exc:
            raise ProviderError(str(exc)) from exc
        text = _THOUGHTS.sub("", text).strip()
        if not text:
            raise ProviderError("the local model had nothing to say")
        return text

    async def chat_stream(self, messages: List[Message]) -> AsyncIterator[str]:
        said = False
        try:
            async for piece in self._ai.stream(
                wire_messages(messages, compact=True),
                max_tokens=self._max_tokens,
                temperature=self._temperature,
                slot=1,
            ):
                said = said or bool(piece.strip())
                yield piece
        except LocalAiError as exc:
            raise ProviderError(str(exc)) from exc
        if not said:
            raise ProviderError("the local model had nothing to say")
