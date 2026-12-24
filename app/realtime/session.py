"""The realtime companion session — Vyra's social brain.

One instance per websocket connection. It owns the conversation state
machine:

::

    LISTENING ──(endpoint + STT)──► THINKING ──(LLM reply)──► SPEAKING
        ▲                                │                        │
        │◄──────── barge-in / TTS finished / timeout ◄────────────┘

Friend-like behaviours implemented here:

* **She waits for you to finish** — endpointing via the VAD, not a button.
* **You can talk over her** — any voice while she speaks pauses her at once
  (``tts.hold``); if you keep talking she yields the floor
  (``tts.interrupt``), if it was nothing she carries on (``tts.resume``).
* **She can start the conversation** — a greeting shortly after you appear
  (or connect), and gentle re-engagement nudges after a lull, capped so she
  never nags.
* **She notices you** — on-device vision labels (present/smiling) feed her
  context and can trigger the greeting when you sit down.
"""

import asyncio
import base64
import difflib
import logging
import random
import re
import time
from typing import Awaitable, Callable, List, Optional, Tuple

from ..characters import get_character
from ..acts import ACTS, parse_act, requested_act
from ..config import Settings
from ..conversation import SessionHistory, build_messages
from ..personality import (
    GREETING_INSTRUCTION,
    SMILE_INSTRUCTION,
    TIRED_INSTRUCTION,
    WELCOME_BACK_INSTRUCTION,
    clean_spoken,
    parse_emotion,
)
from ..providers.base import LLMProvider, ProviderError
from ..schemas import VisionContext
from ..starters import starter_instruction
from . import protocol
from .ears import FRAME_MS, build_detector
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
_NOISE_WORDS = {"the", "uh", "um", "hmm", "mm", "and", "you"}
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
    if t in _NOISE_WORDS:
        return True
    return False


_VISUAL = re.compile(
    r"\b(?:what|how|guess|tell me|describe|who)\b.{0,40}\b(?:i'?m|am i|i am|do i|i look|me|my|this|that|these)\b"
    r".{0,40}\b(?:doing|wearing|holding|look|looks|looking|like|feeling|expression|face|hand|hands|behind|see)\b"
    r"|\bwhat(?:'s| is| are) (?:this|these|that|in my|on my|behind)\b"
    r"|\b(?:can|do|could|did) you see\b|\bwhat (?:can|do) you see\b|\blook at (?:me|my|this|that)\b"
    r"|\bdo i (?:look|seem)\b|\bhow many fingers\b|\bmy (?:expression|face|shirt|outfit|hair|room)\b",
    re.IGNORECASE,
)
_TRAILING = re.compile(
    r"(?:,|\.\.\.|\u2026|-|\b(?:and|but|so|because|or|if|when|then|like|the|a|my|to|um|uh))[.\s]*$",
    re.IGNORECASE,
)


def _words_of(text: str) -> List[str]:
    return re.findall(r"[\w']+", text.lower().replace("\u2019", "'"))


def echoes(heard: str, said: str) -> bool:
    """Whether a snippet is just our own words coming back, roughly misheard."""
    snippet, line = _words_of(heard), _words_of(said)
    if not snippet or not line:
        return False
    target = " ".join(snippet)
    alike = 0.66 if len(snippet) > 1 else 0.8
    for size in {max(1, len(snippet) - 1), len(snippet), len(snippet) + 1}:
        for i in range(max(1, len(line) - size + 1)):
            window = " ".join(line[i : i + size])
            if difflib.SequenceMatcher(None, target, window).ratio() >= alike:
                return True
    return False


def needs_eyes(text: str) -> bool:
    """Whether only the camera could answer this."""
    return bool(_VISUAL.search(text.replace("\u2019", "'")))


def sounds_unfinished(text: str) -> bool:
    """Whether they paused mid-thought rather than stopped."""
    return bool(_TRAILING.search(text.strip()))


_LAUGH_RE = re.compile(r"\b(?:ha){2,}h?\b|\blol\b|\blmao\b|\bhehe+\b", re.IGNORECASE)


def _is_jpeg(b64: str) -> bool:
    try:
        return base64.b64decode(b64[:8], validate=True)[:2] == b"\xff\xd8"
    except ValueError:
        return False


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
        earlier: Optional[List[Tuple[str, str]]] = None,
        tts: Optional[TtsEngine] = None,
        sight: Optional[SightEngine] = None,
        can_hold: bool = False,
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
        # After a dropped connection the phone reminds us what was said.
        for role, text in earlier or []:
            if role == "user":
                self.history.add_user(text)
            else:
                self.history.add_assistant(text)
        self.state = protocol.LISTENING
        self.muted = False

        self._can_hold = can_hold and tts is not None
        self._sees = settings.camera_sight and provider.can_see
        self._frame = ""  # newest camera picture, base64; never stored
        self._frame_at = 0.0
        self._frame_came = asyncio.Event()

        # When their voice is really sounding, and how much of it was heard.
        self._playing_since: Optional[float] = None
        self._words: list = []
        self._remembered = False
        self._unsaid: Optional[Tuple[str, str, Optional[str]]] = None
        self._line: Tuple[str, str, Optional[str]] = ("", "neutral", None)
        # Paused because someone might be talking.
        self._held_at: Optional[float] = None
        self._held_mark: Optional[int] = None
        self._held_total = 0.0
        self._tail_until = 0.0
        self._ended_ms = 0.0

        detector = build_detector(settings.vad_engine, sample_rate) if self._stt else None
        self._neural = detector is not None
        self._vad = VadStream(
            sample_rate=sample_rate,
            frame_ms=FRAME_MS if detector else settings.vad_frame_ms,
            detector=detector,
            start_ms=settings.vad_start_ms,
            end_silence_ms=settings.vad_end_silence_ms,
            min_utterance_ms=settings.vad_min_utterance_ms,
            pre_roll_ms=settings.vad_pre_roll_ms,
            min_rms=settings.vad_min_rms,
            noise_multiplier=settings.vad_noise_multiplier,
            barge_start_ms=settings.barge_min_ms,
            barge_noise_multiplier=settings.barge_noise_multiplier,
            barge_grace_ms=settings.barge_grace_ms,
            max_utterance_ms=settings.vad_max_utterance_ms,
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
        self._began_at: Optional[float] = None  # ms into our line, if over it
        self._utterances: "asyncio.Queue[Tuple[bytes, str]]" = asyncio.Queue(maxsize=4)
        self._hearing_task: Optional[asyncio.Task] = None
        self._transcribing = False
        self._last_audio = 0.0
        self._deaf_until = 0.0
        self._spoken = ""
        self._last_spoke_at = 0.0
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
                vision_frames=self._sight is not None or self._sees,
                vision_on_demand=self._sees and self._sight is None,
                vision_frame_interval=self._settings.vision_frame_interval_seconds,
                sample_rate=self._sample_rate,
            )
        )
        await self._set_state(protocol.LISTENING)
        self._companion_task = asyncio.ensure_future(self._companion_loop())
        if self._stt is not None:
            self._hearing_task = asyncio.ensure_future(self._hearing_loop())

    async def close(self) -> None:
        self._closed = True
        for task in (
            self._think_task,
            self._speak_timeout_task,
            self._companion_task,
            self._hearing_task,
        ):
            if task is not None:
                task.cancel()

    # ------------------------------------------------------------------ #
    # Inbound events (called by the websocket endpoint)
    # ------------------------------------------------------------------ #
    async def on_audio(self, pcm: bytes) -> None:
        if self.muted or self._stt is None:
            return
        now = time.monotonic()
        if self._last_audio and now - self._last_audio > 2.0:
            self._vad.reset()  # the stream stopped mid-word and came back
        self._last_audio = now
        if now < self._deaf_until:
            return  # the tail of our own voice, still ringing in the room
        if self._tail_until and now >= self._tail_until:
            self._tail_until = 0.0
            self._vad.set_barge_mode(False)
        for kind, payload in self._vad.feed(pcm):
            if kind == SPEECH_START:
                self._began_at = self._played_ms()
                await self._on_speech_start()
            elif kind == SPEECH_END:
                # Transcribing takes about a second. Doing it here would hold
                # up everything else the phone is saying meanwhile.
                if self._utterances.full():
                    self._utterances.get_nowait()
                self._utterances.put_nowait((payload, self._said_meanwhile()))
        await self._judge_hold(now)

    # ------------------------------------------------------------------ #
    # Interrupting: pause first, decide after. With the voice paused there is
    # no echo left, so anything still talking is a person.
    # ------------------------------------------------------------------ #
    async def _hold(self) -> None:
        self._held_at = time.monotonic()
        self._held_mark = None
        self._vad.end_sooner(400)
        await self._send(protocol.event("tts.hold", id=self._say_id))

    async def _judge_hold(self, now: float) -> None:
        if self._held_at is None or now - self._held_at < 0.35:
            return  # the pause needs a moment to reach the phone and the room
        if self._held_mark is None:
            self._held_mark = self._vad.voiced_ms
        elif self._vad.voiced_ms - self._held_mark >= 200:
            logger.info("they are talking over me; stopping")
            await self._barge_in()

    def _drop_hold(self) -> None:
        if self._held_at is not None:
            self._held_total += time.monotonic() - self._held_at
        self._held_at = self._held_mark = None
        self._vad.end_sooner(None)

    async def _carry_on(self) -> None:
        """Nobody was talking after all."""
        if self._held_at is None:
            return
        logger.info("false alarm; carrying on")
        self._drop_hold()
        self._vad.false_alarm()
        self._restart_speak_timeout()
        await self._send(protocol.event("tts.resume", id=self._say_id))

    async def _hearing_loop(self) -> None:
        while not self._closed:
            pcm, said = await self._utterances.get()
            self._transcribing = True
            try:
                heard = await self._on_utterance(pcm, said)
                if not heard:
                    await self._resume_if_unanswered()
            except Exception:  # noqa: BLE001 - one bad utterance, keep listening
                logger.exception("could not handle an utterance")
            finally:
                self._transcribing = False

    async def _resume_if_unanswered(self) -> None:
        """A cough cut in. Whatever it interrupted still needs saying."""
        if self._held_at is not None:
            if not self._vad.in_speech and self._utterances.empty():
                await self._carry_on()
            return
        if self._think_task is not None and not self._think_task.done():
            return  # the reply is on its way and waits for silence by itself
        if self._unsaid and self.state == protocol.LISTENING and not self._vad.in_speech:
            text, emotion, gesture = self._unsaid
            self._unsaid = None
            self._think_task = asyncio.ensure_future(
                self._say(text, emotion, gesture=gesture)
            )
            return
        if (
            self.history.awaiting_reply
            and self.state == protocol.LISTENING
            and not self._vad.in_speech
            and self._utterances.empty()
        ):
            self._cancel_think()
            self._think_task = asyncio.ensure_future(self._think())

    async def on_user_text(self, text: str) -> None:
        """Final transcript from the phone (client-STT mode) or typed text."""
        text = text.strip()[:2000]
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
        """One small camera picture. Only the newest is kept, in memory."""
        if self._sees and 0 < len(jpeg_b64) <= 700_000 and _is_jpeg(jpeg_b64):
            self._frame, self._frame_at = jpeg_b64, time.monotonic()
            self._frame_came.set()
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

    async def on_tts_state(self, playing: bool, line: Optional[int] = None) -> None:
        if line is not None and line != self._say_id:
            return  # late news about a line that was already cut off
        if playing:
            if self.state == protocol.SPEAKING:
                # Sound starts now, not when we sent the words. Until it does
                # there is no echo, so they can still cut in freely.
                self._tail_until = 0.0
                if self._playing_since is None:
                    self._playing_since = time.monotonic()
                    self._held_total = 0.0
                self._vad.set_barge_mode(True)
                self._vad.expect_echo()
                self._restart_speak_timeout()
        else:
            if self.state == protocol.SPEAKING and self._neural:
                # Keep listening through the ringing, only a little stricter:
                # people often answer the instant we stop.
                self._tail_until = time.monotonic() + self._settings.echo_tail_seconds
            elif self.state == protocol.SPEAKING and self._stt is not None:
                self._deaf_until = time.monotonic() + self._settings.echo_tail_seconds
                self._vad.reset()
            await self._end_speaking()

    async def on_mic_state(self, muted: bool) -> None:
        self.muted = muted
        self._vad.reset()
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
        await self._ask_for_picture()
        if self.state == protocol.SPEAKING:
            if self._playing_since is not None and self._can_hold:
                if self._held_at is None:
                    await self._hold()
            else:
                await self._barge_in()
        elif self.state == protocol.THINKING:
            # The reply being written waits until they finish. If they really
            # said something it is replaced; if it was a cough, it survives.
            await self._set_state(protocol.LISTENING)

    async def _on_utterance(self, pcm: bytes, said: str = "") -> bool:
        """Returns whether anything was actually said."""
        if self._stt is None:
            return False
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
            return False
        except Exception as exc:  # noqa: BLE001 - STT must never kill a session
            logger.error("STT failed: %s", exc)
            await self._send(protocol.event("error", message=f"STT failed: {exc}"))
            return False
        text = text.strip()
        if not text:
            logger.info(
                "utterance (%.1fs audio) transcribed to empty text — ignored",
                len(pcm) / 2 / self._sample_rate,
            )
            return False
        if is_noise_transcript(text):
            logger.info("ignored noise transcript: %r", text)
            return False
        if echoes(text, said) or self._sounds_like_me(text):
            logger.info("ignored my own echo")
            return False
        logger.info("heard (%.1fs): %r", len(pcm) / 2 / self._sample_rate, text)
        await self._send(protocol.event("user.final", text=text))
        await self._handle_user_final(text)
        return True

    def _sounds_like_me(self, text: str) -> bool:
        """The mic sometimes catches our own last line from the speaker."""
        if self._held_at is None and time.monotonic() - self._last_spoke_at > 4.0:
            return False
        heard = _words_of(text)
        said = set(_words_of(self._spoken))
        if len(heard) < 4:
            return False
        return sum(word in said for word in heard) / len(heard) >= 0.8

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
        self._unsaid = None
        self.history.add_user(text)
        act = requested_act(text)
        if act:
            await self._do(act)
        wait = self._settings.unfinished_pause_seconds if sounds_unfinished(text) else 0.0
        self._think_task = asyncio.ensure_future(
            self._think(look=needs_eyes(text), wait=wait)
        )

    async def _do(self, act: str) -> None:
        """Act something out in the room, and know about it."""
        self._activity = ACTS[act]
        await self._send(protocol.event("scene.do", activity=act))

    # ------------------------------------------------------------------ #
    # Looking
    # ------------------------------------------------------------------ #
    async def _ask_for_picture(self) -> None:
        if self._sees and self._sight is None:
            await self._send(protocol.event("vision.look"))

    async def _picture(self) -> Optional[str]:
        """What the camera sees now, if the app is allowed to share it."""
        if not self._sees or not self._frame:
            await self._ask_for_picture()
            return None
        if time.monotonic() - self._frame_at > 4.0:
            self._frame_came.clear()
            await self._ask_for_picture()
            try:
                await asyncio.wait_for(self._frame_came.wait(), timeout=1.0)
            except asyncio.TimeoutError:
                self._frame = ""  # camera off; an old picture would be a lie
                return None
        return self._frame

    async def _until_quiet(self) -> None:
        """Never start talking over someone who is mid-sentence."""
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and (
            self._transcribing
            or not self._utterances.empty()
            or (self._vad.in_speech and time.monotonic() - self._last_audio < 2.0)
        ):
            await asyncio.sleep(0.03)

    # ------------------------------------------------------------------ #
    # Thinking / speaking
    # ------------------------------------------------------------------ #
    async def _think(
        self,
        extra_instruction: Optional[str] = None,
        gesture: Optional[str] = None,
        look: bool = False,
        wait: float = 0.0,
    ) -> None:
        if wait:
            await asyncio.sleep(wait)
        await self._set_state(protocol.THINKING)
        picture = await self._picture()
        messages = build_messages(
            self.history.turns,
            user_name=self._user_name,
            vision=self.vision,
            max_history_turns=self._settings.max_history_turns,
            extra_instruction=extra_instruction,
            character_id=self._character.id,
            activity=self._activity or None,
            glimpse=self._glimpse.fresh(),
            picture=picture,
            asked_to_look=look,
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
        except Exception:  # noqa: BLE001 - never leave them staring into space
            logger.exception("thinking failed unexpectedly")
            await self._say(_FALLBACK_LINE, "sad", remember=False)
            return
        logger.info("llm raw (%d chars): %r", len(raw), raw[:160])
        raw, act = parse_act(raw)
        text, emotion = parse_emotion(raw)
        text = clean_spoken(text, self._character.name)
        if not text:
            logger.warning(
                "LLM reply parsed to empty text (raw was %r) — asking to repeat",
                raw[:200],
            )
            text, emotion = "Sorry, say that again?", "thinking"
        await self._until_quiet()
        if act and ACTS[act] != self._activity:
            await self._do(act)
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
        self._remembered = remember
        if remember:
            self.history.add_assistant(text)
        self._say_id += 1
        self._spoken = text
        self._line = (text, emotion, gesture)
        self._words = []
        self._playing_since = None
        self._last_activity = time.monotonic()
        await self._set_state(protocol.SPEAKING)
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
            self._words = words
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
        self._began_at = None  # certainly them, even if they use our words
        if self._playing_since is None:
            # Not a sound had come out yet, so it was never said.
            self._unsaid = self._line
            if self._remembered:
                self.history.cut_short("")
        elif self._remembered:
            self.history.cut_short(self._heard_so_far())
        if self._neural and self._playing_since is not None and self._held_at is None:
            # The voice was not paused first, so a last syllable is still out.
            self._tail_until = time.monotonic() + 0.6
        await self._send(protocol.event("tts.interrupt", id=self._say_id))
        await self._end_speaking()

    def _played_ms(self) -> Optional[float]:
        """How far into the current line the voice is; None when silent."""
        if self._playing_since is None:
            # Just finished: its last words may still be in the air.
            return self._ended_ms if self._tail_until else None
        now = self._held_at or time.monotonic()
        return (now - self._playing_since - self._held_total) * 1000

    def _said_meanwhile(self) -> str:
        """Our own words that sounded while they were (perhaps) talking."""
        began, self._began_at = self._began_at, None
        if began is None:
            return ""
        until = self._played_ms()
        until = self._ended_ms if until is None else until
        during = [w for w in self._words if began - 1800 <= w[0] <= until + 200]
        if not during:
            return "" if self._words else self._spoken
        after = [w[1] for w in self._words if w[1] > during[-1][1]]
        return self._spoken[during[0][1] : after[0] if after else None]

    def _heard_so_far(self) -> str:
        played = self._played_ms() or 0.0
        if not self._words:
            return self._spoken  # no timings: assume they caught it
        started = [offset for at, offset in self._words if at <= played]
        rest = [offset for at, offset in self._words if at > played]
        if not started:
            return ""
        return self._spoken[: rest[0] if rest else None].strip()

    async def _end_speaking(self) -> None:
        played = self._played_ms()
        if played is not None:
            self._ended_ms = played
        self._drop_hold()
        self._playing_since = None
        if self._speak_timeout_task is not None:
            self._speak_timeout_task.cancel()
            self._speak_timeout_task = None
        if not self._tail_until:
            self._vad.set_barge_mode(False)
        self._last_activity = time.monotonic()
        if self.state == protocol.SPEAKING:
            self._last_spoke_at = time.monotonic()
            await self._set_state(
                protocol.IDLE if self.muted else protocol.LISTENING
            )

    def _restart_speak_timeout(self) -> None:
        if self._speak_timeout_task is not None:
            self._speak_timeout_task.cancel()

        async def _timeout() -> None:
            # A long story takes longer to say than a quick answer.
            await asyncio.sleep(
                max(self._settings.speak_timeout_seconds, len(self._spoken) / 9 + 12)
            )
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
                if (
                    self._held_at is not None
                    and time.monotonic() - self._held_at > 4.0
                    and not self._transcribing
                    and self._utterances.empty()
                ):
                    await self._carry_on()  # the mic went away while paused
                if self.muted or self.state != protocol.LISTENING:
                    continue
                if self._vad.in_speech:
                    if time.monotonic() - self._last_audio < 2.0:
                        continue
                    self._vad.reset()  # the mic went away mid-sentence
                if self._transcribing or not self._utterances.empty():
                    continue
                if self._think_task is not None and not self._think_task.done():
                    continue
                now = time.monotonic()
                if self._absent_since is not None and now - self._absent_since > 60:
                    continue  # nobody there to talk to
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
                        can_see=bool(self._frame),
                    )
                    self._last_starter_mode = mode
                    await self._say_instruction(instruction, proactive=True)
        except asyncio.CancelledError:
            pass

    # ------------------------------------------------------------------ #
    async def _set_state(self, value: str) -> None:
        self.state = value
        await self._send(protocol.event("state", value=value))
