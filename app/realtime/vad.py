"""Energy-based voice activity detection with endpointing.

Given a ``detector`` (see ``ears.py``) it asks whether a frame *sounds like
speech*, so quiet talkers are heard. Without one it goes by loudness alone.

Feed raw PCM16 mono bytes in any chunk size; the detector reframes to
``frame_ms`` internally and emits:

* ``SPEECH_START`` — sustained voice detected (after ``start_ms``)
* ``SPEECH_END``   — the speaker paused for ``end_silence_ms``; carries the
  full utterance audio including a little pre-roll from before the start.

An adaptive noise floor (EMA over non-speech frames) keeps it stable across
quiet rooms and noisy fans. While Vyra is speaking, the session switches
the detector to *barge-in mode*: a higher threshold and a longer sustain
requirement, so the phone's own speaker doesn't count as an interruption.
"""

import math
import struct
from typing import Callable, List, Optional, Tuple

SPEECH_START = "speech_start"
SPEECH_END = "speech_end"
SPEECH_PAUSE = "speech_pause"  # a short pause: probably the end, not certainly

Event = Tuple[str, bytes]


class VadStream:
    def __init__(
        self,
        sample_rate: int = 16000,
        frame_ms: int = 20,
        start_ms: int = 100,
        end_silence_ms: int = 700,
        min_utterance_ms: int = 300,
        pre_roll_ms: int = 200,
        min_rms: float = 0.010,
        noise_multiplier: float = 3.0,
        barge_start_ms: int = 300,
        barge_noise_multiplier: float = 5.0,
        barge_grace_ms: int = 500,
        max_utterance_ms: int = 25000,
        detector: Optional[Callable[[bytes], float]] = None,
        early_ms: int = 0,
    ) -> None:
        self._early_frames = early_ms // frame_ms
        self._detector = detector
        self.sample_rate = sample_rate
        self.frame_bytes = int(sample_rate * frame_ms / 1000) * 2
        self._frame_ms = frame_ms
        self._start_frames = max(1, start_ms // frame_ms)
        self._end_frames = max(1, end_silence_ms // frame_ms)
        self._min_utt_frames = max(1, min_utterance_ms // frame_ms)
        self._pre_roll_frames = max(0, pre_roll_ms // frame_ms)
        self._min_rms = min_rms
        self._mult = noise_multiplier
        self._barge_start_frames = max(1, barge_start_ms // frame_ms)
        self._barge_mult = barge_noise_multiplier

        self._grace_frames = max(0, barge_grace_ms // frame_ms)
        self._max_utt_frames = max(1, max_utterance_ms // frame_ms)
        self._grace_left = 0
        self._alarm_level = 0.0
        self._echo = 0.0  # how loud the phone's own speaker is in its mic

        self._level = 0.0  # loudness, smoothed over a syllable
        self._gap = 0
        self._voiced_total = 0
        self._short_end: Optional[int] = None

        self._buffer = b""
        self._noise = 0.006  # EMA noise floor, full-scale fraction
        self._barge_mode = False

        self._in_speech = False
        self._voiced_run = 0
        self._silence_run = 0
        self._recent: List[bytes] = []  # pre-roll ring
        self._utterance: List[bytes] = []

    # --- Mode -----------------------------------------------------------
    def set_barge_mode(self, enabled: bool) -> None:
        """Stricter detection while Vyra talks (avoids speaker echo)."""
        if enabled != self._barge_mode:
            self._barge_mode = enabled
            if enabled:
                self._voiced_run = 0
                # A turn boundary: whatever was mid-flight no longer applies.
                self._in_speech = False
                self._silence_run = 0
                self._utterance = []
                self.expect_echo()

    def expect_echo(self) -> None:
        """Their voice is starting: spend a moment learning how it sounds here.

        Whatever the mic hears first is the speaker, not the user, so it sets
        the level a real interruption has to beat.
        """
        self._voiced_run = 0
        if self._detector is not None:
            # How loud the speaker is in the mic rarely changes during a call,
            # so once learned, they can be interrupted from the first word.
            self._grace_left = 0 if self._echo else self._grace_frames
            return
        self._grace_left = self._grace_frames
        self._echo = 0.0

    def false_alarm(self) -> None:
        """That was the speaker, not a person: ask for more next time."""
        self._echo = max(self._echo, self._alarm_level) * 1.15
        self._reset_speech()

    def end_sooner(self, silence_ms: Optional[int]) -> None:
        """Playback is paused on a hunch, so settle it quickly."""
        self._short_end = None if silence_ms is None else max(1, silence_ms // self._frame_ms)

    @property
    def voiced_ms(self) -> int:
        """Speech heard so far, counted from the start of the call."""
        return self._voiced_total * self._frame_ms

    @property
    def silence_ms(self) -> int:
        """How long they have paused, while in the middle of an utterance."""
        return self._silence_run * self._frame_ms if self._in_speech else 0

    def finish(self) -> bytes:
        """They are done; hand over what they said without waiting longer."""
        utterance = b"".join(self._utterance)
        self._reset_speech()
        return utterance

    def reset(self) -> None:
        """Forget anything half-heard (mic muted, stream stopped)."""
        self._buffer = b""
        self._reset_speech()

    @property
    def barging(self) -> bool:
        return self._barge_mode

    @property
    def in_speech(self) -> bool:
        return self._in_speech

    # --- Feeding --------------------------------------------------------
    def feed(self, pcm: bytes) -> List[Event]:
        events: List[Event] = []
        self._buffer += pcm
        while len(self._buffer) >= self.frame_bytes:
            frame = self._buffer[: self.frame_bytes]
            self._buffer = self._buffer[self.frame_bytes :]
            events.extend(self._process_frame(frame))
        return events

    def _process_frame(self, frame: bytes) -> List[Event]:
        if self._detector is not None:
            return self._process_neural(frame)
        events: List[Event] = []
        rms = frame_rms(frame)
        start_frames = (
            self._barge_start_frames if self._barge_mode else self._start_frames
        )
        mult = self._barge_mult if self._barge_mode else self._mult
        threshold = max(self._min_rms, self._noise * mult)
        if self._barge_mode and not self._in_speech:
            if self._grace_left > 0:
                self._grace_left -= 1
                self._echo = max(self._echo, rms)
                self._push_recent(frame)
                return events
            threshold = max(threshold, self._echo * 1.6)
            if rms < threshold:
                # Follow the speaker's level as it rises and falls.
                self._echo = max(self._echo * 0.995, rms)
        voiced = rms >= threshold
        self._voiced_total += voiced

        if not self._in_speech:
            if voiced:
                self._voiced_run += 1
            else:
                self._voiced_run = 0
                # Only quiet frames teach the noise floor, and never the
                # sound of our own voice.
                if not self._barge_mode:
                    self._noise = 0.95 * self._noise + 0.05 * rms
            self._push_recent(frame)
            if self._voiced_run >= start_frames:
                self._in_speech = True
                self._silence_run = 0
                self._utterance = list(self._recent)  # includes pre-roll
                events.append((SPEECH_START, b""))
        else:
            self._utterance.append(frame)
            if voiced:
                self._silence_run = 0
            else:
                self._silence_run += 1
            # A fan or a TV can look like endless speech; cut it off.
            too_long = len(self._utterance) >= self._max_utt_frames
            if too_long and self._silence_run == 0:
                # Treat this level as the room's new normal.
                self._noise = max(self._noise, rms / self._mult)
            if self._silence_run >= (self._short_end or self._end_frames) or too_long:
                utterance = b"".join(self._utterance)
                voiced_frames = len(self._utterance) - self._silence_run
                self._reset_speech()
                if voiced_frames >= self._min_utt_frames:
                    events.append((SPEECH_END, utterance))
        return events

    def _process_neural(self, frame: bytes) -> List[Event]:
        rms = frame_rms(frame)
        self._level += (rms - self._level) * 0.3
        # Once someone is talking, let their voice trail off naturally.
        speech = self._detector(frame) >= (0.35 if self._in_speech else 0.5)
        if self._in_speech:
            self._voiced_total += speech
            self._utterance.append(frame)
            self._silence_run = 0 if speech else self._silence_run + 1
            too_long = len(self._utterance) >= self._max_utt_frames
            if self._silence_run < (self._short_end or self._end_frames) and not too_long:
                if self._early_frames and self._silence_run == self._early_frames:
                    return [(SPEECH_PAUSE, b"".join(self._utterance))]
                return []
            utterance = b"".join(self._utterance)
            self._reset_speech()
            return [(SPEECH_END, utterance)]

        self._push_recent(frame)
        needed = self._start_frames
        if self._barge_mode:
            needed = self._barge_start_frames
            if self._grace_left > 0:
                self._grace_left -= 1
                self._echo = max(self._echo, self._level)
                return []
            if self._level < self._echo * 1.2:
                speech = False
                self._echo = max(self._echo * 0.998, self._level)
        if speech:
            self._voiced_run += 1
            self._voiced_total += 1
            self._gap = 0
        else:
            # Words have tiny holes in them; do not start over for one.
            self._gap += 1
            if self._gap > 2:
                self._voiced_run = 0
        if not speech or self._voiced_run < needed:
            return []
        self._alarm_level = self._level
        self._in_speech = True
        self._silence_run = 0
        self._utterance = list(self._recent)
        return [(SPEECH_START, b"")]

    def _push_recent(self, frame: bytes) -> None:
        if self._pre_roll_frames == 0:
            return
        self._recent.append(frame)
        if len(self._recent) > self._pre_roll_frames:
            self._recent.pop(0)

    def _reset_speech(self) -> None:
        self._in_speech = False
        self._voiced_run = 0
        self._silence_run = 0
        self._utterance = []
        self._recent = []
        self._gap = 0


def frame_rms(frame: bytes) -> float:
    """RMS of a PCM16 frame as a fraction of full scale (0..1)."""
    count = len(frame) // 2
    if count == 0:
        return 0.0
    samples = struct.unpack(f"<{count}h", frame[: count * 2])
    acc = 0
    for sample in samples:
        acc += sample * sample
    return math.sqrt(acc / count) / 32768.0
