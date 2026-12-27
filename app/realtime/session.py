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
    CHANGED_INSTRUCTION,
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
from .aloud import Sentences, mp3_ms
from .ears import FRAME_MS, build_detector, is_hum
from .eyes import BUSY, Journal
from .openers import BLIND, LOOKING, openers, without_repeat
from .sight import Glimpse, SightEngine
from .stt import SttEngine
from .tts import TtsEngine
from .vad import SPEECH_END, SPEECH_PAUSE, SPEECH_START, VadStream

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


# What people say to show they are listening. It is not a bid for the floor.
_LISTENING_NOISE = re.compile(
    r"^(?:(?:m+[- ]?h+m+|mhm+|uh[- ]?huh|hm+|yeah|yep|yup|yes|right|okay|ok|sure|true|"
    r"exactly|totally|nice|cool|wow|oh|ah|aha|really|i see|got it|go on|oh wow|"
    r"(?:ha)+h?|he(?:he)+)[\s,.!?]*){1,3}$",
    re.IGNORECASE,
)


# What a hum is written down as when it is not recognised for what it is.
_MISHEARD_HUM = {"no", "um", "hum", "mom", "mum", "now", "one", "yum", "ohm", "oh", "m"}


# How long someone waits for an answer before the one being made is kept,
# whatever else is said meanwhile. Until then their words are one thought.
_PATIENCE = 5.0
# Checking whether anyone is there. Any reply at all answers that.
_KNOCKING = set("hello hi hey okay ok yeah can you hear me are there anyone".split())
_WAIT = re.compile(
    r"^\W*(?:no|wait|stop|never ?mind|shut up|(?:be )?quiet|hold on|hang on)\b", re.IGNORECASE
)


def just_listening(text: str) -> bool:
    """Whether they were only nodding along ("mm-hm", "yeah", "haha")."""
    return bool(_LISTENING_NOISE.match(text.strip().replace("\u2019", "'")))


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
        can_stream: bool = False,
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
        self._can_stream = can_stream and tts is not None
        # With eyes of our own, pictures are never passed on to the brain.
        self._own_eyes = sight is not None and sight.watches
        self._journal = Journal()
        self._last_notice = time.monotonic()
        self._news: Optional[Tuple[str, float]] = None
        self._cut_in: Optional[str] = None  # what they talked over
        self._owed_since: Optional[float] = None  # they spoke, and heard nothing yet
        self._later: List[str] = []  # said while a reply was on its way
        self._quiet_since: Optional[float] = None  # when they stopped talking
        self._pause_ms = 0
        self._speech_began = 0.0
        # Only the opening words are out; the answer itself is still coming.
        self._opening = False
        self._openers: List[str] = []  # the last few, so as not to repeat them
        self._opened_at = 0.0
        self._rest: Optional[Tuple[str, str, Optional[str]]] = None
        self._watching: Optional[asyncio.Task] = None
        # Two sentences ahead is plenty; the voice service balks at a crowd.
        self._voices = asyncio.Semaphore(2)
        self._writing = False  # the reply being spoken is still being written
        self._early: Optional[Tuple[int, "asyncio.Task[str]"]] = None
        self._sees = (
            settings.camera_sight and provider.can_see and not self._own_eyes
        )
        self._frame = ""  # newest camera picture, base64; never stored
        self._frame_at = 0.0
        self._saw_picture = False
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
            early_ms=settings.vad_early_ms,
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
        self._utterances: "asyncio.Queue[tuple]" = asyncio.Queue(maxsize=4)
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
                vision_local=self._own_eyes,
                vision_frame_interval=(
                    self._settings.watch_interval_seconds
                    if self._own_eyes
                    else self._settings.vision_frame_interval_seconds
                ),
                sample_rate=self._sample_rate,
            )
        )
        await self._set_state(protocol.LISTENING)
        self._companion_task = asyncio.ensure_future(self._companion_loop())
        if self._stt is not None:
            self._hearing_task = asyncio.ensure_future(self._hearing_loop())
        if self._own_eyes:
            self._waking = asyncio.ensure_future(self._sight.warm_up())

    async def close(self) -> None:
        self._closed = True
        for task in (
            self._think_task,
            self._speak_timeout_task,
            self._companion_task,
            self._hearing_task,
            self._watching,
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
        self._pause_ms = max(self._vad.silence_ms, self._settings.vad_quick_end_ms)
        for kind, payload in self._vad.feed(pcm):
            if kind == SPEECH_START:
                self._began_at = self._played_ms()
                await self._on_speech_start()
            elif kind == SPEECH_PAUSE:
                self._start_early(payload)
            elif kind == SPEECH_END:
                self._they_finished(payload, now)
        if self._sounds_finished():
            self._they_finished(self._vad.finish(), now)
        await self._judge_hold(now)

    def _they_finished(self, pcm: bytes, now: float) -> None:
        quiet_since = now - self._pause_ms / 1000
        # Transcribing takes a moment. Doing it here would hold up everything
        # else the phone is saying meanwhile.
        if self._utterances.full():
            self._utterances.get_nowait()
        self._utterances.put_nowait(
            (pcm, self._said_meanwhile(), self._take_early(), quiet_since)
        )

    def _sounds_finished(self) -> bool:
        """A whole sentence and a short pause: people answer right there. The
        longer wait is for those who stop halfway through a thought."""
        quick = self._settings.vad_quick_end_ms
        if not quick or self._early is None or self._vad.silence_ms < quick:
            return False
        voiced, task = self._early
        if voiced != self._vad.voiced_ms or not task.done():
            return False
        if task.cancelled() or task.exception() is not None:
            return False
        text = task.result().strip()
        return bool(text) and not sounds_unfinished(text)

    # Most pauses this long are the end, so their words are worked out while we
    # wait to be sure. If they carry on, that work is simply thrown away.
    def _start_early(self, pcm: bytes) -> None:
        if self._tts is not None:
            self._tts.prepare()
        if self._stt is None or self._transcribing:
            return
        if self._early is not None and not self._early[1].done():
            return  # one at a time; the processor has other things to do
        task = asyncio.ensure_future(self._stt.transcribe(pcm, self._sample_rate))
        task.add_done_callback(lambda t: t.cancelled() or t.exception())
        self._early = (self._vad.voiced_ms, task)

    def _take_early(self) -> Optional["asyncio.Task[str]"]:
        early, self._early = self._early, None
        if early is None or early[0] != self._vad.voiced_ms:
            return None  # they said more after that pause
        return early[1]

    # ------------------------------------------------------------------ #
    # Interrupting: pause first, decide after. With the voice paused there is
    # no echo left, so anything still talking is a person.
    # ------------------------------------------------------------------ #
    async def _hold(self) -> None:
        self._held_at = time.monotonic()
        self._held_mark = None
        if self._playing_since is not None:
            self._vad.end_sooner(400)
        await self._send(protocol.event("tts.hold", id=self._say_id))

    async def _judge_hold(self, now: float) -> None:
        if self._held_at is None or now - self._held_at < 0.35:
            return  # the pause needs a moment to reach the phone and the room
        if (
            now - self._held_at > 1.5
            and not self._vad.in_speech
            and not self._transcribing
            and self._utterances.empty()
        ):
            # Whoever it was has gone quiet, and nothing is left to decide.
            await self._carry_on()
            return
        if not self._being_heard():
            return  # nothing was heard yet, so there is nothing to interrupt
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
        if self._playing_since is not None:
            if self._vad.barging and not self._opening:
                self._vad.false_alarm()
            self._vad.set_barge_mode(True)
        self._restart_speak_timeout()
        await self._send(protocol.event("tts.resume", id=self._say_id))

    async def _hearing_loop(self) -> None:
        while not self._closed:
            pcm, said, early, ended = await self._utterances.get()
            self._transcribing = True
            try:
                heard = await self._on_utterance(pcm, said, early, ended)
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
            logger.info("read: %r", text)
            await self._handle_user_final(text, typed=True)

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
        if not self._saw_picture:
            self._saw_picture = True
            logger.info("the first camera picture of this call arrived")
        if self._sees and 0 < len(jpeg_b64) <= 700_000 and _is_jpeg(jpeg_b64):
            self._keep_frame(jpeg_b64)
        elif self._own_eyes and 0 < len(jpeg_b64) <= 700_000 and _is_jpeg(jpeg_b64):
            self._keep_frame(jpeg_b64)
        if self._sight is None or self._describing:
            return
        try:
            jpeg = base64.b64decode(jpeg_b64)
        except Exception:  # noqa: BLE001 - malformed frame, skip
            return
        self._describing = True

        async def _describe() -> None:
            began = time.monotonic()
            try:
                if self._own_eyes:
                    self._watching = asyncio.ensure_future(self._watch(jpeg))
                    await asyncio.wait([self._watching])
                    # Rest as long as that took, so the graphics card is never
                    # kept busier than half the time, whoever it is shared with.
                    await asyncio.sleep(min(6.0, time.monotonic() - began))
                    return
                text = await self._sight.describe(jpeg)
                if text:
                    self._glimpse.update(text)
                    logger.info("glimpse: %s", text)
            finally:
                self._describing = False

        asyncio.ensure_future(_describe())

    def _keep_frame(self, jpeg_b64: str) -> None:
        self._frame, self._frame_at = jpeg_b64, time.monotonic()
        self._frame_came.set()

    async def _watch(self, jpeg: bytes) -> None:
        seen = await self._sight.watch(jpeg)
        if seen is None or self._closed:
            return
        before = self._journal.now
        news = self._journal.add(seen)
        if before is None or (before.activity, before.mood) != (seen.activity, seen.mood):
            logger.info("i see: %s [%s, %s]", seen.doing, seen.activity, seen.mood)
        if news:
            logger.info("that changed: %s", news)
            self._news = (news, time.monotonic())

    async def on_tts_state(self, playing: bool, line: Optional[int] = None) -> None:
        if line is not None and line != self._say_id:
            return  # late news about a line that was already cut off
        if playing:
            if not self._opening:
                self._owed_since = None
            if self.state == protocol.SPEAKING:
                # Sound starts now, not when we sent the words. Until it does
                # there is no echo, so they can still cut in freely.
                self._tail_until = 0.0
                if self._playing_since is None:
                    self._playing_since = time.monotonic()
                    self._held_total = 0.0
                self._restart_speak_timeout()
                if (
                    self._can_hold
                    and self._vad.in_speech
                    and time.monotonic() - self._speech_began > 0.5
                ):
                    # Talking since before our sound: we both started at once.
                    if self._held_at is None:
                        await self._hold()
                    return
                self._vad.set_barge_mode(True)
                self._vad.expect_echo()
        else:
            if self.state == protocol.SPEAKING and self._neural:
                # Keep listening through the ringing, only a little stricter:
                # people often answer the instant we stop.
                self._tail_until = time.monotonic() + self._settings.echo_tail_seconds
            elif self.state == protocol.SPEAKING and self._stt is not None:
                self._deaf_until = time.monotonic() + self._settings.echo_tail_seconds
                self._vad.reset()
            await self._end_speaking()
            self._owed_since = None
            self._answer_the_rest()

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
        self._last_activity = self._speech_began = time.monotonic()
        if self._tts is not None:
            self._tts.prepare()  # by the time they finish, it is ready
        await self._ask_for_picture()
        if self.state == protocol.SPEAKING:
            # Before the first sound this only keeps the reply waiting. Throwing
            # it away at every noise meant that in a lively room, or with
            # someone who talks a lot, no reply was ever heard.
            if self._can_hold:
                if self._held_at is None:
                    await self._hold()
            else:
                await self._barge_in()
        elif self.state == protocol.THINKING:
            # The reply being written waits until they finish. If they really
            # said something it is replaced; if it was a cough, it survives.
            await self._set_state(protocol.LISTENING)

    async def _on_utterance(
        self,
        pcm: bytes,
        said: str = "",
        early: Optional["asyncio.Task[str]"] = None,
        ended: Optional[float] = None,
    ) -> bool:
        """Returns whether anything was actually said."""
        if self._stt is None:
            return False
        try:
            # A wedged native call (e.g. a broken CUDA runtime) must never
            # freeze the session's receive loop — that's how orphan sessions
            # and reconnect storms happen.
            text = await asyncio.wait_for(
                early or self._stt.transcribe(pcm, self._sample_rate),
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
        murmur = just_listening(text) or (
            " ".join(_words_of(text)) in _MISHEARD_HUM
            and is_hum(pcm, self._sample_rate)
        )
        if murmur and self._nodding_along():
            logger.info("they are just listening along: %r", text)
            return False
        logger.info("heard (%.1fs): %r", len(pcm) / 2 / self._sample_rate, text)
        await self._send(protocol.event("user.final", text=text))
        await self._handle_user_final(text, ended=ended)
        return True

    def _nodding_along(self) -> bool:
        """They made a listening noise over us, and we had more to say.

        Near the end of a line "yeah" is an answer, so then it counts.
        """
        if self._held_at is not None:
            heard = self._heard_so_far()
            return self._writing or len(self._spoken[len(heard):].split()) >= 4
        if self._rest is not None and self.state == protocol.LISTENING:
            self._unsaid, self._rest = self._rest, None
            return True
        return False

    def _sounds_like_me(self, text: str) -> bool:
        """The mic sometimes catches our own last line from the speaker."""
        if self._held_at is None and time.monotonic() - self._last_spoke_at > 4.0:
            return False
        heard = _words_of(text)
        said = set(_words_of(self._spoken))
        if len(heard) < 4:
            return False
        return sum(word in said for word in heard) / len(heard) >= 0.8

    def _being_heard(self) -> bool:
        """Our answer is sounding, not merely the "Hmm" before it."""
        return self._playing_since is not None and not self._opening

    def _reply_is_near(self) -> bool:
        """They have waited a while, and the answer is about to be heard."""
        if self._owed_since is None or self._being_heard():
            return False
        if time.monotonic() - self._owed_since < _PATIENCE:
            return False
        return self.state == protocol.SPEAKING or (
            self._think_task is not None and not self._think_task.done()
        )

    async def _keep_for_later(self, text: str, typed: bool) -> None:
        """Starting over again would leave them in silence even longer."""
        logger.info("a reply is about to be heard, so this waits its turn")
        act = requested_act(text)
        if act:
            await self._do(act)
        if typed or act or not set(_words_of(text)) <= _KNOCKING:
            self._later.append(text)
        if (
            self._held_at is not None
            and not self._vad.in_speech
            and self._utterances.empty()
        ):
            await self._carry_on()

    def _answer_the_rest(self) -> None:
        """Now that the reply was heard, turn to what they added meanwhile."""
        if not self._later or self.muted:
            return
        if self._think_task is not None and not self._think_task.done():
            return
        text = " ".join(self._later)
        self._later = []
        self.history.add_user(text)
        self._owed_since = time.monotonic()
        self._think_task = asyncio.ensure_future(self._think(look=needs_eyes(text)))

    async def _handle_user_final(
        self, text: str, typed: bool = False, ended: Optional[float] = None
    ) -> None:
        self._nudges = 0
        self._nudge_gap = self._settings.proactive_idle_seconds * self._rng.uniform(
            0.8, 1.3
        )
        self._greeted = True  # they spoke first; skip the scripted greeting
        self._last_activity = time.monotonic()
        # Working out words takes a moment. If we began to speak meanwhile, they
        # were not talking over us.
        before_us = (
            ended is not None
            and self._being_heard()
            and ended < self._playing_since
        )
        self._quiet_since = ended
        if (before_us or self._reply_is_near()) and not _WAIT.match(text):
            await self._keep_for_later(text, typed)
            return
        if self._owed_since is not None and not self._being_heard():
            logger.info("they added something before my reply; thinking again")
        if self.state == protocol.SPEAKING:
            await self._barge_in()
        self._cancel_think()
        self._unsaid = self._rest = self._news = None
        for earlier in self._later:
            self.history.add_user(earlier)
        self._later = []
        self.history.add_user(text)
        if self._owed_since is None:
            self._owed_since = time.monotonic()
        act = requested_act(text)
        if act:
            await self._do(act)
        wait = self._settings.unfinished_pause_seconds if sounds_unfinished(text) else 0.0
        self._think_task = asyncio.ensure_future(
            self._think(
                look=needs_eyes(text), wait=wait, opener=None if typed else (text, bool(act))
            )
        )

    async def _do(self, act: str) -> None:
        """Act something out in the room, and know about it."""
        self._activity = ACTS[act]
        await self._send(protocol.event("scene.do", activity=act))

    # ------------------------------------------------------------------ #
    # Looking
    # ------------------------------------------------------------------ #
    async def _ask_for_picture(self) -> None:
        if self._own_eyes or (self._sees and self._sight is None):
            await self._send(protocol.event("vision.look"))

    async def _picture(self) -> Optional[str]:
        """What the camera sees now, if the app is allowed to share it."""
        if not (self._sees or self._own_eyes) or not self._frame:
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
            (
                (self._transcribing or not self._utterances.empty())
                # After a long wait, speak in the first gap there is.
                and not self._reply_is_near()
            )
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
        opener: Optional[Tuple[str, bool]] = None,
    ) -> None:
        if wait:
            await asyncio.sleep(wait)
        opening = self._pick_opener(*opener) if opener and not look else None
        await self._set_state(protocol.THINKING)
        seen = None
        if self._own_eyes:
            if self._watching is not None and self._journal.fresh():
                self._watching.cancel()  # one graphics card; answering comes first
            picture = None
            seen = await self._look_out_loud() if look else None
            if look and not self._frame and not self._journal.fresh():
                await self._until_quiet()
                await self._say(self._rng.choice(BLIND), "thinking")
                return
            seen = " ".join(filter(None, (self._journal.note(), seen))) or None
        else:
            picture = await self._picture()
        cut_in, self._cut_in = self._cut_in, None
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
            seen=seen,
            cut_in=cut_in,
            blind=self._own_eyes and not self._journal.fresh() and not look,
            opened=opening[0] if opening else None,
        )
        if self._can_stream:
            await self._think_aloud(
                messages,
                proactive=extra_instruction is not None,
                gesture=gesture,
                opening=opening,
            )
            return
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

    def _pick_opener(self, heard: str, act: bool) -> Optional[Tuple[str, str]]:
        """Something to say at once, if it is ready and was not just said."""
        if not self._can_stream or time.monotonic() - self._opened_at < 4.0:
            return None
        fitting = [
            (text, mood)
            for text, mood in openers(heard, act)
            if text not in self._openers[-2:] and self._tts.has(text, mood)
        ]
        if not fitting:
            return None
        choice = self._rng.choice(fitting)
        self._openers = self._openers[-7:] + [choice[0]]
        self._opened_at = time.monotonic()
        return choice

    async def _open_with(self, text: str, mood: str) -> float:
        """Says the opening words; returns how long they last."""
        await self._begin_line(text, mood, False, None)
        self._opening = True
        words: list = []
        audio = await self._tts.synthesize(text, words, mood)
        self._words = words
        await self._send(
            protocol.event(
                "assistant.audio", id=self._say_id, part=0, at=0, text=text, format="mp3",
                audio_b64=base64.b64encode(audio).decode(), words=words,
            )
        )
        if self._quiet_since is not None:
            logger.info(
                "%r, %.1fs after they stopped", text, time.monotonic() - self._quiet_since
            )
        return mp3_ms(audio)

    async def _look_out_loud(self) -> str:
        """Look, and if that takes a moment, say so like anyone would."""
        looking = asyncio.ensure_future(self._look_closely())
        try:
            done, _ = await asyncio.wait([looking], timeout=0.3)
            if not done and self._tts is not None:
                await self._until_quiet()
                await self._say(self._rng.choice(LOOKING), "thinking", remember=False)
                found = await looking
                for _ in range(120):  # let them finish that sentence first
                    if self.state != protocol.SPEAKING:
                        break
                    await asyncio.sleep(0.05)
                await self._set_state(protocol.THINKING)
                return found
            return await looking
        finally:
            looking.cancel()

    async def _look_closely(self) -> str:
        """They asked about something only eyes can answer."""
        frame = await self._picture()
        said = next(
            (t.content for t in reversed(self.history.turns) if t.role == "user"), ""
        )
        found = None
        if frame:
            if self._watching is not None:
                self._watching.cancel()  # this matters more than a routine look
            try:
                found = await asyncio.wait_for(
                    self._sight.answer(base64.b64decode(frame), said[-300:]),
                    timeout=5 if self._journal.fresh() else 9,
                )
            except asyncio.TimeoutError:
                logger.warning("looking took too long")
        if found:
            logger.info("looked closely: %s", found)
            return f"They want you to look. Looking closely, you see this: {found}"
        if self._journal.fresh():
            return "They want you to look. Answer from what you can see right now."
        return (
            "They want you to look, but you can't make them out right now. "
            "Say so plainly. Never guess."
        )

    async def _think_aloud(
        self,
        messages: list,
        proactive: bool,
        gesture: Optional[str],
        opening: Optional[Tuple[str, str]] = None,
    ) -> None:
        """Speak each sentence as soon as it exists."""
        writer = Sentences(self._character.name)
        lines: "asyncio.Queue[Optional[Tuple[str, asyncio.Task]]]" = asyncio.Queue()
        voices: List[asyncio.Task] = []
        broke: List[str] = []

        def voice(sentences: List[str]) -> None:
            for text in sentences:
                if opening and not voices:
                    text = without_repeat(opening[0], text)
                words: list = []
                task = asyncio.ensure_future(self._voice(text, words, writer.emotion))
                voices.append(task)
                lines.put_nowait((text, task))

        async def write() -> None:
            try:
                async for delta in self._provider.chat_stream(messages):
                    voice(writer.feed(delta))
            except ProviderError as exc:
                logger.error("LLM failed: %s", exc)
                broke.append(str(exc))
            except Exception as exc:  # noqa: BLE001 - never leave them hanging
                logger.exception("thinking failed unexpectedly")
                broke.append(str(exc))
            finally:
                voice(writer.finish())
                lines.put_nowait(None)

        writing = asyncio.ensure_future(write())
        self._writing = True
        part, whole, length = 0, "", 0.0
        try:
            if opening:
                await self._until_quiet()
                length = await self._open_with(*opening)
                part, whole = 1, opening[0]
            item = await lines.get()
            if item is None and opening:
                if broke:
                    await self._send(protocol.event("error", message=broke[0]))
                voice(
                    ["Watch this." if writer.act else _FALLBACK_LINE if broke
                     else "Sorry, say that again?"]
                )
                lines.put_nowait(None)
                item = await lines.get()
            if item is None:
                if writer.act:
                    # They got up and did it without a word; say something.
                    await self._do(writer.act)
                    await self._say("Okay, okay. Watch this.", writer.emotion or "happy")
                elif broke:
                    await self._send(protocol.event("error", message=broke[0]))
                    await self._say(_FALLBACK_LINE, "sad", remember=False)
                else:
                    await self._say("Sorry, say that again?", "thinking")
                return
            await self._until_quiet()
            if proactive and self._said_before(item[0]):
                logger.info("nothing new to say, so saying nothing")
                await self._set_state(protocol.LISTENING)
                return
            if writer.act and ACTS[writer.act] != self._activity:
                await self._do(writer.act)
            while item is not None:
                text, task = item
                at = len(whole) + 1 if whole else 0
                whole = f"{whole} {text}" if whole else text
                emotion = writer.emotion or "neutral"
                if part == 0:
                    await self._begin_line(
                        text, emotion, proactive, gesture or pick_gesture(text)
                    )
                else:
                    self._spoken = whole
                    self._line = (whole, emotion, None)
                    self.history.say_more(whole)
                    await self._send(
                        protocol.event(
                            "assistant.more", id=self._say_id, text=whole, emotion=emotion
                        )
                    )
                asked = time.monotonic()
                audio, words = await task
                if self._opening:
                    self._opening = False  # from here on they hear the answer
                    if self._playing_since is not None:
                        self._owed_since = None
                if self._quiet_since is not None and not proactive:
                    now = time.monotonic()
                    logger.info(
                        "answering %.1fs after they stopped (waited %.1fs for the voice)",
                        now - self._quiet_since, now - asked,
                    )
                    self._quiet_since = None
                if not audio:
                    # The phone's own voice takes over for all that is left.
                    await writing
                    rest = [text]
                    while (later := await lines.get()) is not None:
                        rest.append(later[0])
                    text = " ".join(rest)
                    whole = whole[:at] + text
                    self._spoken = whole
                    self.history.say_more(whole)
                self._words = self._words + [
                    [int(start + length), offset + at] for start, offset in words
                ]
                length += mp3_ms(audio) if audio else 0
                await self._send(
                    protocol.event(
                        "assistant.audio",
                        id=self._say_id,
                        part=part,
                        at=at,
                        text=text,
                        format="mp3",
                        audio_b64=base64.b64encode(audio).decode() if audio else "",
                        words=words if audio else [],
                    )
                )
                self._restart_speak_timeout()
                part += 1
                item = await lines.get() if audio else None
            await self._send(protocol.event("assistant.end", id=self._say_id))
            logger.info("said (%s): %r", self._line[1], whole[:200])
            if writer.act and ACTS[writer.act] != self._activity:
                await self._do(writer.act)
        finally:
            self._writing = False
            for task in (writing, *voices):
                task.cancel()

    def _said_before(self, text: str) -> bool:
        said = [t.content for t in self.history.turns[-8:] if t.role == "assistant"]
        return len(_words_of(text)) >= 3 and any(echoes(text, line) for line in said)

    async def _voice(self, text: str, words: list, emotion: Optional[str]) -> tuple:
        async with self._voices:
            return await self._tts.synthesize(text, words, emotion), words

    async def _begin_line(
        self,
        text: str,
        emotion: str,
        proactive: bool,
        gesture: Optional[str],
        remember: bool = True,
    ) -> None:
        self._remembered = remember
        if remember:
            self.history.add_assistant(text)
        self._say_id += 1
        self._opening = False
        self._spoken = text
        self._line = (text, emotion, gesture)
        self._words = []
        self._rest = None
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

    async def _say(
        self,
        text: str,
        emotion: str,
        proactive: bool = False,
        remember: bool = True,
        gesture: Optional[str] = None,
    ) -> None:
        await self._begin_line(text, emotion, proactive, gesture, remember)
        if self._tts is not None:
            words: list = []
            audio = await self._tts.synthesize(text, words, emotion)
            self._words = words
            # Empty audio_b64 = explicit "fall back to device TTS" signal.
            await self._send(
                protocol.event(
                    "assistant.audio",
                    id=self._say_id,
                    part=0,
                    at=0,
                    text=text,
                    format="mp3",
                    audio_b64=base64.b64encode(audio).decode() if audio else "",
                    words=words if audio else [],
                )
            )
            await self._send(protocol.event("assistant.end", id=self._say_id))

    async def _say_instruction(
        self,
        instruction: str,
        proactive: bool,
        gesture: Optional[str] = None,
    ) -> None:
        if (
            self._owed_since is not None
            and self._think_task is not None
            and not self._think_task.done()
        ):
            return  # they asked something; answering that comes first
        self._cancel_think()
        self._think_task = asyncio.ensure_future(
            self._think(extra_instruction=instruction, gesture=gesture)
        )

    async def _barge_in(self) -> None:
        """The user started talking over Vyra — she yields the floor."""
        writing = self._writing  # cancelling clears it
        self._cancel_think()
        self._began_at = None  # certainly them, even if they use our words
        if not self._being_heard():
            # Not a sound had come out yet, so it was never said. A reply that
            # was not even finished is thought through again instead.
            self._unsaid = None if writing else self._line
            if self._remembered:
                self.history.cut_short("")
        elif self._remembered:
            heard = self._heard_so_far()
            self.history.cut_short(heard)
            rest = self._spoken[len(heard):].strip()
            if len(rest.split()) >= 4:
                self._rest = (rest, self._line[1], None)
                self._cut_in = (
                    f'They cut in just after you said "{heard[-120:]}". They have '
                    f'not heard the rest: "{rest[:200]}". Respond to what they '
                    "say first. Go back to your point only if it still matters, "
                    "the way people do."
                )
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
            self._speak_timeout_task = None  # or ending would cancel this too
            await self._end_speaking()
            self._answer_the_rest()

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
                seen = self._journal.fresh()
                if seen is not None and seen.activity in BUSY:
                    self._last_activity = now  # leave them be for now
                    continue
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
                if self._news is not None and self._may_remark(now):
                    news, self._news = self._news[0], None
                    self._last_notice = now
                    await self._say_instruction(
                        CHANGED_INSTRUCTION.format(news=news), proactive=True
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
                        can_see=bool(self._journal.fresh() or (self._sees and self._frame)),
                    )
                    self._last_starter_mode = mode
                    await self._say_instruction(instruction, proactive=True)
        except asyncio.CancelledError:
            pass

    def _may_remark(self, now: float) -> bool:
        """Friends notice things; they do not give a running commentary."""
        if now - self._news[1] > 20:
            self._news = None  # stale: they have moved on
            return False
        return (
            self._settings.vision_reactions
            and now
            - max(self._last_notice, self._last_vision_react, self._last_tired_react)
            >= self._settings.notice_cooldown_seconds
            and now - self._last_activity >= 2.5
        )

    # ------------------------------------------------------------------ #
    async def _set_state(self, value: str) -> None:
        self.state = value
        await self._send(protocol.event("state", value=value))
