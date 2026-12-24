"""The provider contract every LLM backend implements.

Messages use the OpenAI-style shape ``{"role": ..., "content": ...}`` with
roles ``system`` / ``user`` / ``assistant``; each provider maps that to its
own wire format. The rest of the codebase never knows which provider it got.
"""

import abc
from typing import Any, AsyncIterator, Dict, List, Optional

Message = Dict[str, Any]

# A message may carry ``image``: one JPEG, base64, of what the camera sees.
SEEN = "[The picture is your friend on the call, live, right now.]"
UNSEEN = (
    "[The camera picture did not come through this time. If they ask what you "
    "can see, say you can't make it out right now. Never guess.]"
)


def has_image(messages: List[Message]) -> bool:
    return any(m.get("image") for m in messages)


def _content(message: Message, compact: bool, images: bool) -> Any:
    text = message.get("compact", message["content"]) if compact else message["content"]
    if not message.get("image"):
        return text
    if not images:
        return f"{text}\n{UNSEEN}" if message.get("admit") else text
    url = f"data:image/jpeg;base64,{message['image']}"
    return [
        {"type": "text", "text": f"{text}\n{SEEN}"},
        {"type": "image_url", "image_url": {"url": url}},
    ]


def wire_messages(
    messages: List[Message], compact: bool = False, images: bool = False
) -> List[Message]:
    """Messages as sent to a model.

    A system message may carry a shorter ``compact`` twin: small local models
    get that one, because a long prompt is the slowest thing you can ask of a CPU.
    """
    return [
        {"role": m["role"], "content": _content(m, compact, images)} for m in messages
    ]


class ProviderError(RuntimeError):
    """Raised when a provider call fails (network, auth, bad response)."""


class LLMProvider(abc.ABC):
    name: str = "base"
    model: str = ""
    can_see: bool = False  # understands messages that carry a picture

    @abc.abstractmethod
    async def chat(self, messages: List[Message]) -> str:
        """Return the full completion for ``messages``."""

    async def look(self, messages: List[Message]) -> Optional[str]:
        """Answer with the attached picture in view, or None if it cannot."""
        return None

    @abc.abstractmethod
    def chat_stream(self, messages: List[Message]) -> AsyncIterator[str]:
        """Yield completion deltas for ``messages``."""

    async def aclose(self) -> None:  # pragma: no cover - trivial default
        """Release any underlying resources (HTTP clients)."""
        return None
