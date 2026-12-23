"""Server-side neural text-to-speech.

``edge`` uses Microsoft Edge's free neural voices (no key needed) — a
genuinely natural voice instead of the robotic device engine. The
MP3 is synthesized here and shipped to the phone over the websocket; if
synthesis fails (offline, throttled) the app falls back to device TTS for
that utterance, so nobody goes mute.

Word timings travel with the audio so the app can move the lips to them.
"""

import asyncio
import logging
from typing import List, Optional

from ..characters import Character, get_character
from ..config import Settings

logger = logging.getLogger("vyra.tts")

try:  # pragma: no cover - optional dependency
    import edge_tts  # type: ignore

    _EDGE_AVAILABLE = True
except Exception:  # pragma: no cover - optional dependency
    edge_tts = None  # type: ignore
    _EDGE_AVAILABLE = False


class TtsEngine:
    """Interface: synthesize speech, returning MP3 bytes (or None to skip).

    ``words``, when given, is filled with ``[start_ms, text_offset]`` pairs.
    """

    name = "base"

    async def synthesize(
        self, text: str, words: Optional[List[List[int]]] = None
    ) -> Optional[bytes]:
        raise NotImplementedError


class EdgeTts(TtsEngine):
    name = "edge"

    def __init__(self, voice: str, rate: str, pitch: str, timeout: float) -> None:
        self._voice = voice
        self._rate = rate
        self._pitch = pitch
        self._timeout = timeout

    async def synthesize(
        self, text: str, words: Optional[List[List[int]]] = None
    ) -> Optional[bytes]:
        try:
            return await asyncio.wait_for(self._run(text, words), timeout=self._timeout)
        except Exception as exc:  # noqa: BLE001 - voice must never kill a turn
            logger.warning(
                "edge-tts failed (%s) — phone will fall back to device TTS", exc
            )
            return None

    async def _run(
        self, text: str, words: Optional[List[List[int]]]
    ) -> Optional[bytes]:
        communicate = edge_tts.Communicate(
            text,
            voice=self._voice,
            rate=self._rate,
            pitch=self._pitch,
            boundary="WordBoundary",
        )
        chunks = []
        cursor = 0
        async for chunk in communicate.stream():
            if chunk.get("type") == "audio":
                chunks.append(chunk["data"])
            elif chunk.get("type") == "WordBoundary" and words is not None:
                at = text.find(chunk["text"], cursor)
                if at >= 0:
                    words.append([int(chunk["offset"] // 10_000), at])
                    cursor = at + len(chunk["text"])
        audio = b"".join(chunks)
        return audio or None


class FakeTts(TtsEngine):
    """Deterministic engine for tests."""

    name = "fake"

    def __init__(self) -> None:
        self.spoken: list = []

    async def synthesize(
        self, text: str, words: Optional[List[List[int]]] = None
    ) -> Optional[bytes]:
        self.spoken.append(text)
        if words is not None:
            words.append([0, 0])
        return b"ID3FAKEMP3" + text[:8].encode()


def tts_mode(settings: Settings) -> str:
    """What session.ready reports: 'server' or 'device'."""
    kind = settings.tts_provider.strip().lower()
    if kind == "edge" and _EDGE_AVAILABLE:
        return "server"
    if kind == "fake":
        return "server"
    return "device"


def build_tts(
    settings: Settings, character: Optional[Character] = None
) -> Optional[TtsEngine]:
    character = character or get_character(None)
    tuned = character.id == "vyra"  # .env overrides apply to her alone
    kind = settings.tts_provider.strip().lower()
    if kind == "edge":
        if not _EDGE_AVAILABLE:
            logger.warning(
                "TTS_PROVIDER=edge but edge-tts is not installed "
                "(pip install -r requirements.txt). Using device TTS."
            )
            return None
        return EdgeTts(
            voice=(tuned and settings.edge_tts_voice) or character.neural_voice,
            rate=(tuned and settings.edge_tts_rate) or character.neural_rate,
            pitch=(tuned and settings.edge_tts_pitch) or character.neural_pitch,
            timeout=settings.tts_timeout_seconds,
        )
    if kind == "fake":
        return FakeTts()
    return None
