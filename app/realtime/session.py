"""The realtime companion session — Vyra's social brain.

One instance per websocket connection. It owns the conversation state
machine:

::

    LISTENING ──(endpoint + STT)──► THINKING ──(LLM reply)──► SPEAKING
        ▲                                │                        │
        │◄──────── barge-in / TTS finished / timeout ◄────────────┘

Friend-like behaviours implemented here:

* **She waits for you to finish** — endpointing via the VAD, not a button.
* **You can talk over her** — sustained voice while she speaks sends
  ``tts.interrupt`` (barge-in) and she yields the floor.
* **She can start the conversation** — a greeting shortly after you appear
  (or connect), and gentle re-engagement nudges after a lull, capped so she
  never nags.
* **She notices you** — on-device vision labels (present/smiling) feed her
  context and can trigger the greeting when you sit down.
"""

import asyncio
import base64
import logging
import random
import re
import time
from typing import Awaitable, Callable, Optional

from ..characters import get_character
from ..config import Settings
from ..conversation import SessionHistory, build_messages
from ..personality import (
    GREETING_INSTRUCTION,
    SMILE_INSTRUCTION,
    TIRED_INSTRUCTION,
    WELCOME_BACK_INSTRUCTION,
    parse_emotion,
)
from ..providers.base import LLMProvider, ProviderError
from ..schemas import VisionContext
from ..starters import starter_instruction
from . import protocol
from .sight import Glimpse, SightEngine
from .stt import SttEngine
from .tts import TtsEngine
from .vad import SPEECH_END, SPEECH_START, VadStream

logger = logging.getLogger("vyra.session")

SendFn = Callable[[dict], Awaitable[None]]

_FALLBACK_LINE = (
    "Hmm, I couldn't reach my brain just now. Give me a second and try again?"
)

# Whisper reliably hallucinates these on noise, breaths, and TTS echo tails.
# A phantom turn is worse than a dropped grunt: it cancels the user's real
# pending turn and makes Vyra answer things nobody said.
_NOISE_WORDS = {
    "you", "the", "uh", "um", "hmm", "mm", "so", "and", "yeah", "okay",
    "ok", "oh", "bye", "hi", "hey", "thanks", "thank you",
}
_NOISE_PHRASES = {
    "thanks for watching", "thank you for watching",
    "we'll see you in the next one", "see you in the next one",
    "see you in the next video", "please subscribe", "the end",
    "subtitles by the amara org community",
}


def is_noise_transcript(text: str) -> bool:
    """True when a transcript looks like a Whisper noise hallucination."""
    t = re.sub(r"[^\w\s']", " ", text.lower()).strip()
    t = re.sub(r"\s+", " ", t)
    if not t:
        return True
    if t in _NOISE_PHRASES:
        return True
    words = t.split()
    if len(set(words)) == 1 and len(words) >= 3:  # "and and and and"
        return True
    if len(words) <= 2 and t in _NOISE_WORDS:
        return True
    return False


_LAUGH_RE = re.compile(r"\b(?:ha){2,}h?\b|\blol\b|\blmao\b|\bhehe+\b", re.IGNORECASE)


def pick_gesture(text: str) -> Optional[str]:
    """Server-chosen avatar pose for a spoken line (None = no override)."""
    if _LAUGH_RE.search(text):
        return "laugh"
    return None


class RealtimeSession:
    def __init__(
        self,
        send: SendFn,
        settings: Settings,
        provider: LLMProvider,
        stt: Optional[SttEngine],
        user_name: Optional[str] = None,
        sample_rate: int = 16000,
        greet: bool = True,
        client_stt: bool = False,
        character_id: Optional[str] = None,
        tts: Optional[TtsEngine] = None,
        sight: Optional[SightEngine] = None,
    ) -> None:
        self._send = send
        self._settings = settings
        self._provider = provider
        self._stt = None if client_stt else stt
        self._tts = tts
        self._sight = sight
        self._glimpse = Glimpse()
        self._describing = False
        self._rng = random.Random()
        self._last_starter_mode: Optional[str] = None
        self._user_name = user_name
        self._character = get_character(character_id)
        self._activity = ""
        self._sample_rate = sample_rate
        self._greet_enabled = greet and settings.greet_on_connect

        self.history = SessionHistory(settings.max_history_turns)
        self.state = protocol.LISTENING
        self.muted = False

        self._vad = VadStream(
            sample_rate=sample_rate,
            frame_ms=settings.vad_frame_ms,
            start_ms=settings.vad_start_ms,
            end_silence_ms=settings.vad_end_silence_ms,
            min_utterance_ms=settings.vad_min_utterance_ms,
            pre_roll_ms=settings.vad_pre_roll_ms,
            min_rms=settings.vad_min_rms,
            noise_multiplier=settings.vad_noise_multiplier,
            barge_start_ms=settings.barge_min_ms,
            barge_noise_multiplier=settings.barge_noise_multiplier,
        )

        self.vision: Optional[VisionContext] = None
        self._absent_since: Optional[float] = None
        self._eyes_low_since: Optional[float] = None
        self._was_smiling = False
        self._last_vision_react = 0.0
        self._last_tired_react = 0.0
        self._say_id = 0
        self._greeted = False
        self._nudges = 0
        self._nudge_gap = settings.proactive_idle_seconds * self._rng.uniform(
            0.8, 1.3
        )
        self._started_at = time.monotonic()
        self._last_activity = time.monotonic()

        self._think_task: Optional[asyncio.Task] = None
        self._speak_timeout_task: Optional[asyncio.Task] = None
        self._companion_task: Optional[asyncio.Task] = None
        self._closed = False

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #
    async def start(self) -> None:
        await self._send(
            protocol.event(
                "session.ready",
                provider=self._provider.name,
                model=self._provider.model,
                stt="server" if self._stt else "client",
                tts="server" if self._tts else "device",
                vision_frames=self._sight is not None,
                vision_frame_interval=self._settings.vision_frame_interval_seconds,
                sample_rate=self._sample_rate,
            )
        )
        await self._set_state(protocol.LISTENING)
        self._companion_task = asyncio.ensure_future(self._companion_loop())

    async def close(self) -> None:
        self._closed = True
        for task in (self._think_task, self._speak_timeout_task, self._companion_task):
            if task is not None:
                task.cancel()

    # ------------------------------------------------------------------ #
    # Inbound events (called by the websocket endpoint)
    # ------------------------------------------------------------------ #
    async def on_audio(self, pcm: bytes) -> None:
        if self.muted or self._stt is None:
            return
        for kind, payload in self._vad.feed(pcm):
            if kind == SPEECH_START:
                await self._on_speech_start()
            elif kind == SPEECH_END:
                await self._on_utterance(payload)

    async def on_user_text(self, text: str) -> None:
        """Final transcript from the phone (client-STT mode) or typed text."""
        text = text.strip()
        if text:
            await self._handle_user_final(text)

    def on_scene(self, activity: str) -> None:
        """What the character is visibly doing in the app's room."""
        self._activity = " ".join(activity.split())[:80]

    async def on_vision(self, vision: VisionContext) -> None:
        was_present = self.vision.present if self.vision else False
        arrived = vision.present and not was_present
        left = was_present and not vision.present
        self.vision = vision
        now = time.monotonic()

        if left:
            self._absent_since = now
        # Their friend just sat down and nothing has been said yet → greet.
        if (
            arrived
            and self._greet_enabled
            and not self._greeted
            and self.history.user_turn_count == 0
            and self.state == protocol.LISTENING
        ):
            self._greeted = True
            await self._say_instruction(
                GREETING_INSTRUCTION, proactive=True, gesture="wave"
            )
            self._absent_since = None
            return

        if not self._settings.vision_reactions or self.muted:
            return
        can_react = (
            self.state == protocol.LISTENING
            and not self._vad.in_speech
            and now - self._last_vision_react
            >= self._settings.vision_react_cooldown_seconds
        )

        # Welcome them back after they stepped away for a while.
        if (
            arrived
            and can_react
            and self._absent_since is not None
            and now - self._absent_since
            >= self._settings.welcome_back_after_seconds
        ):
            self._last_vision_react = now
            self._absent_since = None
            await self._say_instruction(
                WELCOME_BACK_INSTRUCTION, proactive=True, gesture="wave"
            )
            return
        if arrived:
            self._absent_since = None

        # A smile she notices (edge-triggered, cooled down).
        if vision.smiling and not self._was_smiling and can_react:
            self._was_smiling = True
            self._last_vision_react = now
            await self._say_instruction(SMILE_INSTRUCTION, proactive=True)
            return
        self._was_smiling = vision.smiling

        # Heavy eyes → tired check-in (sustained + long cooldown).
        if vision.present and vision.eyes_open < self._settings.tired_eyes_threshold:
            if self._eyes_low_since is None:
                self._eyes_low_since = now
        else:
            self._eyes_low_since = None

    async def on_vision_frame(self, jpeg_b64: str) -> None:
        """A periodic downscaled camera frame -> one-line scene glimpse."""
        if self._sight is None or self._describing:
            return
        try:
            jpeg = base64.b64decode(jpeg_b64)
        except Exception:  # noqa: BLE001 - malformed frame, skip
            return
        self._describing = True

        async def _describe() -> None:
            try:
                text = await self._sight.describe(jpeg)
                if text:
                    self._glimpse.update(text)
                    logger.info("glimpse: %s", text)
            finally:
                self._describing = False

        asyncio.ensure_future(_describe())

    async def on_tts_state(self, playing: bool) -> None:
        if playing:
            self._restart_speak_timeout()
        else:
            await self._end_speaking()

    async def on_mic_state(self, muted: bool) -> None:
        self.muted = muted
        if muted:
            await self._set_state(protocol.IDLE)
        else:
            self._last_activity = time.monotonic()
            if self.state == protocol.IDLE:
                await self._set_state(protocol.LISTENING)

    # ------------------------------------------------------------------ #
    # Speech events
    # ------------------------------------------------------------------ #
    async def _on_speech_start(self) -> None:
        self._last_activity = time.monotonic()
        if self.state == protocol.SPEAKING:
            await self._barge_in()
        elif self.state == protocol.THINKING:
            # They kept talking — drop the pending reply and keep listening.
            self._cancel_think()
            await self._set_state(protocol.LISTENING)

    async def _on_utterance(self, pcm: bytes) -> None:
        if self._stt is None:
            return
        try:
            # A wedged native call (e.g. a broken CUDA runtime) must never
            # freeze the session's receive loop — that's how orphan sessions
            # and reconnect storms happen.
            text = await asyncio.wait_for(
                self._stt.transcribe(pcm, self._sample_rate),
                timeout=self._settings.stt_timeout_seconds,
            )
        except asyncio.TimeoutError:
            logger.error(
                "STT timed out after %.0fs — check WHISPER_DEVICE (cpu is "
                "the safe choice)", self._settings.stt_timeout_seconds,
            )
            return
        except Exception as exc:  # noqa: BLE001 - STT must never kill a session
            logger.error("STT failed: %s", exc)
            await self._send(protocol.event("error", message=f"STT failed: {exc}"))
            return
        text = text.strip()
        if not text:
            logger.info(
                "utterance (%.1fs audio) transcribed to empty text — ignored",
                len(pcm) / 2 / self._sample_rate,
            )
            return
        if is_noise_transcript(text):
            logger.info("ignored noise transcript: %r", text)
            return
        logger.info("heard (%.1fs): %r", len(pcm) / 2 / self._sample_rate, text)
        await self._send(protocol.event("user.final", text=text))
        await self._handle_user_final(text)

    async def _handle_user_final(self, text: str) -> None:
        self._nudges = 0
        self._nudge_gap = self._settings.proactive_idle_seconds * self._rng.uniform(
            0.8, 1.3
        )
        self._greeted = True  # they spoke first; skip the scripted greeting
        self._last_activity = time.monotonic()
        if self.state == protocol.SPEAKING:
            await self._barge_in()
        self._cancel_think()
        self.history.add_user(text)
        self._think_task = asyncio.ensure_future(self._think())

    # ------------------------------------------------------------------ #
    # Thinking / speaking
    # ------------------------------------------------------------------ #
    async def _think(
        self,
        extra_instruction: Optional[str] = None,
        gesture: Optional[str] = None,
    ) -> None:
        await self._set_state(protocol.THINKING)
        messages = build_messages(
            self.history.turns,
            user_name=self._user_name,
            vision=self.vision,
            max_history_turns=self._settings.max_history_turns,
            extra_instruction=extra_instruction,
            character_id=self._character.id,
            activity=self._activity or None,
            glimpse=self._glimpse.fresh(),
        )
        try:
            raw = await self._provider.chat(messages)
        except asyncio.CancelledError:
            raise
        except ProviderError as exc:
            logger.error("LLM failed: %s", exc)
            await self._send(protocol.event("error", message=str(exc)))
            await self._say(_FALLBACK_LINE, "sad", remember=False)
            return
        logger.info("llm raw (%d chars): %r", len(raw), raw[:160])
        text, emotion = parse_emotion(raw)
        if not text:
            logger.warning(
                "LLM reply parsed to empty text (raw was %r) — asking to repeat",
                raw[:200],
            )
            text, emotion = "Sorry, say that again?", "thinking"
        await self._say(
            text,
            emotion,
            proactive=extra_instruction is not None,
            gesture=gesture or pick_gesture(text),
        )

    async def _say(
        self,
        text: str,
        emotion: str,
        proactive: bool = False,
        remember: bool = True,
        gesture: Optional[str] = None,
    ) -> None:
        if remember:
            self.history.add_assistant(text)
        self._say_id += 1
        self._last_activity = time.monotonic()
        await self._set_state(protocol.SPEAKING)
        self._vad.set_barge_mode(True)
        await self._send(
            protocol.event(
                "assistant.say",
                id=self._say_id,
                text=text,
                emotion=emotion,
                proactive=proactive,
                gesture=gesture or "",
            )
        )
        self._restart_speak_timeout()
        if self._tts is not None:
            words: list = []
            audio = await self._tts.synthesize(text, words)
            # Empty audio_b64 = explicit "fall back to device TTS" signal.
            await self._send(
                protocol.event(
                    "assistant.audio",
                    id=self._say_id,
                    format="mp3",
                    audio_b64=base64.b64encode(audio).decode() if audio else "",
                    words=words if audio else [],
                )
            )

    async def _say_instruction(
        self,
        instruction: str,
        proactive: bool,
        gesture: Optional[str] = None,
    ) -> None:
        self._cancel_think()
        self._think_task = asyncio.ensure_future(
            self._think(extra_instruction=instruction, gesture=gesture)
        )

    async def _barge_in(self) -> None:
        """The user started talking over Vyra — she yields the floor."""
        self._cancel_think()
        await self._send(protocol.event("tts.interrupt", id=self._say_id))
        await self._end_speaking()

    async def _end_speaking(self) -> None:
        if self._speak_timeout_task is not None:
            self._speak_timeout_task.cancel()
            self._speak_timeout_task = None
        self._vad.set_barge_mode(False)
        self._last_activity = time.monotonic()
        if self.state == protocol.SPEAKING:
            await self._set_state(
                protocol.IDLE if self.muted else protocol.LISTENING
            )

    def _restart_speak_timeout(self) -> None:
        if self._speak_timeout_task is not None:
            self._speak_timeout_task.cancel()

        async def _timeout() -> None:
            await asyncio.sleep(self._settings.speak_timeout_seconds)
            logger.warning("speak timeout — phone never reported TTS finish")
            await self._end_speaking()

        self._speak_timeout_task = asyncio.ensure_future(_timeout())

    def _cancel_think(self) -> None:
        if self._think_task is not None and not self._think_task.done():
            self._think_task.cancel()
        self._think_task = None

    # ------------------------------------------------------------------ #
    # Proactivity — Vyra can start the conversation
    # ------------------------------------------------------------------ #
    async def _companion_loop(self) -> None:
        try:
            while not self._closed:
                await asyncio.sleep(0.25)
                if self.muted or self.state != protocol.LISTENING:
                    continue
                if self._vad.in_speech:
                    continue
                now = time.monotonic()
                if (
                    self._greet_enabled
                    and not self._greeted
                    and self.history.user_turn_count == 0
                    and now - self._started_at >= self._settings.greeting_delay_seconds
                ):
                    self._greeted = True
                    await self._say_instruction(
                        GREETING_INSTRUCTION, proactive=True, gesture="wave"
                    )
                    continue
                if (
                    self._settings.vision_reactions
                    and self._eyes_low_since is not None
                    and now - self._eyes_low_since
                    >= self._settings.tired_after_seconds
                    and now - self._last_tired_react
                    >= self._settings.tired_react_cooldown_seconds
                ):
                    self._last_tired_react = now
                    self._eyes_low_since = None
                    await self._say_instruction(
                        TIRED_INSTRUCTION, proactive=True, gesture="stretch"
                    )
                    continue
                if (
                    self._nudges < self._settings.proactive_max_nudges
                    and now - self._last_activity >= self._nudge_gap
                ):
                    self._nudges += 1
                    # Each re-engagement waits longer than the last (with
                    # jitter) — persistent early, respectful later.
                    self._nudge_gap *= 1.6 * self._rng.uniform(0.9, 1.15)
                    mode, instruction = starter_instruction(
                        self.history.user_turn_count,
                        rng=self._rng,
                        exclude=self._last_starter_mode,
                        sparks=self._character.sparks,
                    )
                    self._last_starter_mode = mode
                    await self._say_instruction(instruction, proactive=True)
        except asyncio.CancelledError:
            pass

    # ------------------------------------------------------------------ #
    async def _set_state(self, value: str) -> None:
        self.state = value
        await self._send(protocol.event("state", value=value))
