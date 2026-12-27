"""Server-side neural text-to-speech.

``edge`` uses Microsoft Edge's free neural voices (no key needed) — a
genuinely natural voice instead of the robotic device engine. The
MP3 is synthesized here and shipped to the phone over the websocket; if
synthesis fails (offline, throttled) the app falls back to device TTS for
that utterance, so nobody goes mute.

Word timings travel with the audio so the app can move the lips to them.
"""

import asyncio
import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from ..characters import CHARACTERS, Character, get_character
from ..config import Settings
from .aloud import delivery
from .lines import Lines, get_lines
from .openers import everything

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

    def prepare(self) -> None:
        """Words will be needed in a moment."""

    def has(self, text: str, emotion: Optional[str] = None) -> bool:
        """Whether this can be said without any wait."""
        return False

    async def stock(self, lines: Sequence[Tuple[str, str]]) -> None:
        """Record ``(text, emotion)`` lines so that later ``has`` them."""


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


CLIPS = Path(__file__).resolve().parent.parent.parent / "voice_cache"


class Clips:
    """Short lines worth keeping, on disk so each is only ever made once."""

    def __init__(self, folder: Path) -> None:
        self._folder = folder
        self._loaded: Dict[str, Tuple[bytes, List[List[int]]]] = {}

    @staticmethod
    def key(*parts: str) -> str:
        return hashlib.sha1("|".join(parts).encode()).hexdigest()[:20]

    def get(self, key: str) -> Optional[Tuple[bytes, List[List[int]]]]:
        if key not in self._loaded:
            try:
                words = json.loads((self._folder / f"{key}.json").read_text("utf8"))
                self._loaded[key] = ((self._folder / f"{key}.mp3").read_bytes(), words)
            except (OSError, ValueError):
                return None
        return self._loaded[key]

    def put(self, key: str, audio: bytes, words: List[List[int]]) -> None:
        self._loaded[key] = (audio, words)
        try:
            self._folder.mkdir(exist_ok=True)
            (self._folder / f"{key}.mp3").write_bytes(audio)
            (self._folder / f"{key}.json").write_text(json.dumps(words), "utf8")
        except OSError as exc:
            logger.warning("could not keep a voice clip: %s", exc)


class EdgeTts(TtsEngine):
    name = "edge"

    def __init__(
        self,
        voice: str,
        rate: str,
        pitch: str,
        timeout: float,
        lines: Optional[Lines] = None,
        clips: Optional[Clips] = None,
    ) -> None:
        self._lines = lines
        self._clips = clips
        self._voice = voice
        self._rate = rate
        self._pitch = pitch
        self._timeout = timeout

    def prepare(self) -> None:
        if self._lines is not None:
            self._lines.prepare()

    def _key(self, text: str, emotion: Optional[str]) -> str:
        return Clips.key(self._voice, *delivery(self._rate, self._pitch, emotion), text)

    def has(self, text: str, emotion: Optional[str] = None) -> bool:
        return self._clips is not None and self._clips.get(self._key(text, emotion)) is not None

    async def stock(self, lines: Sequence[Tuple[str, str]]) -> None:
        for text, emotion in lines:
            if self._clips is None or self.has(text, emotion):
                continue
            words: List[List[int]] = []
            audio = await self.synthesize(text, words, emotion)
            if audio and words:
                self._clips.put(self._key(text, emotion), audio, words)
            await asyncio.sleep(0.5)  # there is no hurry, and the service is free

    async def synthesize(
        self,
        text: str,
        words: Optional[List[List[int]]] = None,
        emotion: Optional[str] = None,
    ) -> Optional[bytes]:
        if self.has(text, emotion):
            audio, timing = self._clips.get(self._key(text, emotion))
            if words is not None:
                words.extend([list(w) for w in timing])
            return audio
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

        async def attempt(number: int) -> Tuple[Optional[bytes], List[List[int]]]:
            own: List[List[int]] = []
            if self._lines is not None and number < _LINES - 1:
                return await self._run(text, own, emotion, sound, self._lines), own
            return await self._run(text, own, emotion, sound), own

        async def wait_for_sound() -> None:
            await sound.wait()

        tasks: List[asyncio.Task] = []
        listening = asyncio.ensure_future(wait_for_sound())
        try:
            while len(tasks) < _LINES and not sound.is_set():
                newest = asyncio.ensure_future(attempt(len(tasks)))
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
        lines: Optional[Lines] = None,
    ) -> Optional[bytes]:
        rate, pitch = delivery(self._rate, self._pitch, emotion)
        if lines is not None:
            stream = lines.speak(text, self._voice, rate, pitch)
        else:
            stream = edge_tts.Communicate(
                text,
                voice=self._voice,
                rate=rate,
                pitch=pitch,
                boundary="WordBoundary",
            ).stream()
        chunks = []
        cursor = 0
        spoken_until = 0.0
        async for chunk in stream:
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
            lines=get_lines() if settings.tts_open_lines else None,
            clips=Clips(CLIPS) if settings.quick_openers else None,
        )
    if kind == "fake":
        return FakeTts()
    return None


async def record_openers(settings: Settings) -> None:
    """Once, a few minutes of quiet work: everyone's opening words."""
    for character in CHARACTERS.values():
        engine = build_tts(settings, character)
        if engine is None:
            return
        await engine.stock(everything())
    logger.info("everyone has their opening words ready")
