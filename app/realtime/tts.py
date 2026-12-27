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
import time
from typing import List, Optional, Tuple

from ..characters import Character, get_character
from ..config import Settings
from .aloud import delivery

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
        self,
        text: str,
        words: Optional[List[List[int]]] = None,
        emotion: Optional[str] = None,
    ) -> Optional[bytes]:
        raise NotImplementedError


# These files are 48 kbit/s at 24 kHz: 144-byte frames of 24 ms each.
_FRAME_BYTES, _FRAME_MS = 144, 24
_BREATH_MS = 240  # silence left after the last word
_STALL_SECONDS = 1.2  # it usually speaks within 0.7; one in ten or so hangs
_LINES = 3
_LAST_WAIT = 2.5  # with every line silent, how long until we give up on them


def trim_tail(audio: bytes, spoken_until_ms: float) -> bytes:
    """Drop the long silence the service adds, or every sentence of a reply
    would be followed by an awkward gap."""
    if spoken_until_ms <= 0:
        return audio
    frames = int((spoken_until_ms + _BREATH_MS) / _FRAME_MS) + 1
    return audio[: frames * _FRAME_BYTES]


class EdgeTts(TtsEngine):
    name = "edge"

    def __init__(self, voice: str, rate: str, pitch: str, timeout: float) -> None:
        self._voice = voice
        self._rate = rate
        self._pitch = pitch
        self._timeout = timeout

    async def synthesize(
        self,
        text: str,
        words: Optional[List[List[int]]] = None,
        emotion: Optional[str] = None,
    ) -> Optional[bytes]:
        try:
            return await asyncio.wait_for(
                self._persist(text, words, emotion), timeout=self._timeout
            )
        except Exception as exc:  # noqa: BLE001 - voice must never kill a turn
            logger.warning(
                "edge-tts failed (%s) — phone will fall back to device TTS",
                str(exc) or type(exc).__name__,
            )
            return None

    async def _persist(
        self, text: str, words: Optional[List[List[int]]], emotion: Optional[str]
    ) -> Optional[bytes]:
        """The service now and then stalls or drops a connection. Somebody is
        waiting to hear this, so a second one is opened when that happens and
        the first to finish is used."""

        sound = asyncio.Event()  # any of them has begun to speak

        async def attempt() -> Tuple[Optional[bytes], List[List[int]]]:
            own: List[List[int]] = []
            return await self._run(text, own, emotion, sound), own

        async def wait_for_sound() -> None:
            await sound.wait()

        tasks: List[asyncio.Task] = []
        listening = asyncio.ensure_future(wait_for_sound())
        try:
            while len(tasks) < _LINES and not sound.is_set():
                newest = asyncio.ensure_future(attempt())
                tasks.append(newest)
                await asyncio.wait(
                    [newest, listening],
                    timeout=_STALL_SECONDS,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if newest.done() and newest.exception() is None:
                    break
            # Better the phone's own voice now than this one much later.
            give_up = time.monotonic() + _LAST_WAIT
            while not sound.is_set() and not any(
                t.done() and t.exception() is None for t in tasks
            ):
                silent = [t for t in tasks if not t.done()]
                left = give_up - time.monotonic()
                if not silent:
                    break  # all of them failed; the reason is raised below
                if left <= 0:
                    raise RuntimeError("every line stayed silent")
                await asyncio.wait(
                    [listening, *silent],
                    timeout=left,
                    return_when=asyncio.FIRST_COMPLETED,
                )
            error: Optional[BaseException] = None
            for finished in asyncio.as_completed(tasks):
                try:
                    audio, own = await finished
                except Exception as exc:  # noqa: BLE001 - the other may do better
                    error = exc
                    continue
                if words is not None:
                    words.extend(own)
                return audio
            raise error or RuntimeError("no voice")
        finally:
            for task in (listening, *tasks):
                task.cancel()
            await asyncio.gather(listening, *tasks, return_exceptions=True)

    async def _run(
        self,
        text: str,
        words: Optional[List[List[int]]],
        emotion: Optional[str],
        sound: Optional[asyncio.Event] = None,
    ) -> Optional[bytes]:
        rate, pitch = delivery(self._rate, self._pitch, emotion)
        communicate = edge_tts.Communicate(
            text,
            voice=self._voice,
            rate=rate,
            pitch=pitch,
            boundary="WordBoundary",
        )
        chunks = []
        cursor = 0
        spoken_until = 0.0
        async for chunk in communicate.stream():
            if chunk.get("type") == "audio":
                chunks.append(chunk["data"])
                if sound is not None:
                    sound.set()
            elif chunk.get("type") == "WordBoundary":
                spoken_until = (chunk["offset"] + chunk.get("duration", 0)) / 10_000
                if words is None:
                    continue
                at = text.find(chunk["text"], cursor)
                if at >= 0:
                    words.append([int(chunk["offset"] // 10_000), at])
                    cursor = at + len(chunk["text"])
        audio = b"".join(chunks)
        return trim_tail(audio, spoken_until) or None


class FakeTts(TtsEngine):
    """Deterministic engine for tests."""

    name = "fake"

    def __init__(self) -> None:
        self.spoken: list = []

    async def synthesize(
        self,
        text: str,
        words: Optional[List[List[int]]] = None,
        emotion: Optional[str] = None,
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
