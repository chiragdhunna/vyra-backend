"""Open phone lines to the Edge voice service.

``edge_tts`` dials anew for every sentence, which takes longer than the
sentence takes to make: about 1.3 s against 0.25 s on a line that is already
open. So lines are opened when the user starts to talk and used again after.

This borrows the message format from inside ``edge_tts``. Should an update of
it move things around, ``available`` turns false and sentences are fetched the
ordinary, slower way.
"""

import asyncio
import json
import logging
import time
from typing import AsyncIterator, List, Optional, Tuple

logger = logging.getLogger("vyra.lines")

try:  # pragma: no cover - optional dependency
    import aiohttp
    from edge_tts import communicate as _edge
    from edge_tts.constants import SEC_MS_GEC_VERSION, WSS_HEADERS, WSS_URL
    from edge_tts.drm import DRM

    _parts = (
        _edge.TTSConfig, _edge.mkssml, _edge.ssml_headers_plus_data, _edge.connect_id,
        _edge.date_to_string, _edge.SSL_CTX, _edge.escape, _edge.unescape,
        _edge.remove_incompatible_characters, DRM.generate_sec_ms_gec, DRM.headers_with_muid,
    )
    available = True
except Exception:  # pragma: no cover - optional dependency
    available = False

_FRESH = 7.0  # the service hangs up on a line left idle for longer
_SETTINGS = (
    "Content-Type:application/json; charset=utf-8\r\nPath:speech.config\r\n\r\n"
    '{"context":{"synthesis":{"audio":{"metadataoptions":{'
    '"sentenceBoundaryEnabled":"false","wordBoundaryEnabled":"true"},'
    '"outputFormat":"audio-24khz-48kbitrate-mono-mp3"}}}}\r\n'
)


class LineDropped(RuntimeError):
    """The service hung up before it had finished."""


class Lines:
    def __init__(self) -> None:
        self._idle: List[Tuple[object, float]] = []  # (line, last used)
        self._dialling: set = set()
        self._closing: set = set()
        self._session: Optional["aiohttp.ClientSession"] = None

    async def _dial(self):
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(trust_env=True)
        line = await self._session.ws_connect(
            f"{WSS_URL}&ConnectionId={_edge.connect_id()}"
            f"&Sec-MS-GEC={DRM.generate_sec_ms_gec()}"
            f"&Sec-MS-GEC-Version={SEC_MS_GEC_VERSION}",
            compress=15,
            headers=DRM.headers_with_muid(WSS_HEADERS),
            ssl=_edge.SSL_CTX,
        )
        await line.send_str(f"X-Timestamp:{_edge.date_to_string()}\r\n{_SETTINGS}")
        return line

    def _hang_up(self, line) -> None:
        task = asyncio.ensure_future(line.close())
        self._closing.add(task)  # a reference, or it may vanish half done
        task.add_done_callback(self._forget)

    def _forget(self, task: "asyncio.Task") -> None:
        self._dialling.discard(task)
        self._closing.discard(task)
        if not task.cancelled() and task.exception() is not None:
            logger.debug("a line failed: %r", task.exception())

    def _prune(self) -> None:
        now, kept = time.monotonic(), []
        for line, used in self._idle:
            if line.closed or now - used > _FRESH:
                self._hang_up(line)
            else:
                kept.append((line, used))
        self._idle = kept

    def prepare(self, count: int = 2) -> None:
        """Words will be needed soon. Returns at once; dialling goes on."""
        self._prune()

        async def dial() -> None:
            self._idle.append((await self._dial(), time.monotonic()))

        for _ in range(count - len(self._idle) - len(self._dialling)):
            task = asyncio.ensure_future(dial())
            self._dialling.add(task)
            task.add_done_callback(self._forget)

    async def speak(self, text: str, voice: str, rate: str, pitch: str) -> AsyncIterator[dict]:
        """Yields what ``edge_tts.Communicate.stream`` would."""
        self._prune()
        used_before = bool(self._idle)
        line = self._idle.pop()[0] if used_before else await self._dial()
        finished = False
        try:
            started = False
            try:
                async for chunk in self._ask(line, text, voice, rate, pitch):
                    started = True
                    yield chunk
            except (LineDropped, aiohttp.ClientError, ConnectionError):
                if started or not used_before:
                    raise
                # It had hung up while nobody was talking; dial again.
                self._hang_up(line)
                line = await self._dial()
                async for chunk in self._ask(line, text, voice, rate, pitch):
                    yield chunk
            finished = True
        finally:
            if finished and not line.closed:
                self._idle.append((line, time.monotonic()))
            else:
                self._hang_up(line)  # still busy with words nobody wants

    async def _ask(self, line, text, voice, rate, pitch) -> AsyncIterator[dict]:
        config = _edge.TTSConfig(voice, rate, "+0%", pitch, "WordBoundary")
        await line.send_str(
            _edge.ssml_headers_plus_data(
                _edge.connect_id(),
                _edge.date_to_string(),
                _edge.mkssml(
                    config, _edge.escape(_edge.remove_incompatible_characters(text))
                ),
            )
        )
        async for message in line:
            if message.type == aiohttp.WSMsgType.BINARY:
                size = int.from_bytes(message.data[:2], "big")
                sound = message.data[size + 2 :]
                if b"Path:audio" in message.data[: size + 2] and sound:
                    yield {"type": "audio", "data": sound}
            elif message.type == aiohttp.WSMsgType.TEXT:
                head, _, body = message.data.partition("\r\n\r\n")
                if "Path:turn.end" in head:
                    return
                if "Path:audio.metadata" in head:
                    for item in json.loads(body)["Metadata"]:
                        if item["Type"] == "WordBoundary":
                            yield {
                                "type": "WordBoundary",
                                "offset": item["Data"]["Offset"],
                                "duration": item["Data"]["Duration"],
                                "text": _edge.unescape(item["Data"]["text"]["Text"]),
                            }
            else:
                break
        raise LineDropped("the voice service hung up")

    async def close(self) -> None:
        for task in list(self._dialling):
            task.cancel()
        self._idle.clear()
        if self._session is not None:
            await self._session.close()


_shared: Optional[Lines] = None


def get_lines() -> Optional[Lines]:
    """One set for every call; the voice is chosen per sentence."""
    global _shared
    if not available:
        return None
    if _shared is None:
        _shared = Lines()
    return _shared


async def close_lines() -> None:
    global _shared
    lines, _shared = _shared, None
    if lines is not None:
        await lines.close()
