"""Voices made on this PC, for when a second of waiting is too long.

Supertonic 2 turns a sentence into speech in about 0.4 s on two processor
threads. The online voices take 1 to 3.5 s, so they are now the backup.

Files live in ``local_ai/voices/supertonic/`` (see the README). No files, or
no ``supertonic`` package, and the online voices are used as before.
"""

import io
import logging
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional, Tuple

from ..config import Settings

logger = logging.getLogger("vyra.speaker")

ROOT = Path(__file__).resolve().parent.parent.parent
_RATE = 44100
_STEPS = 8  # its best quality; 5 saves a tenth of a second and is rougher
_LOUDNESS = 0.11  # like the online voices; its own is a third of that
_LEAD, _TAIL = 0.03, 0.24  # seconds of quiet kept around the words
_PITCH = 160.0  # Hz, about the middle of the five voices


def find_voices(folder: Path) -> Optional[Path]:
    needed = ("duration_predictor", "text_encoder", "vector_estimator", "vocoder")
    if all((folder / "onnx" / f"{name}.onnx").is_file() for name in needed):
        return folder
    return None


_LIGHT = frozenset(
    "a an the of to and in is it i on at for was be or as that this you me my he she we do "
    "did but".split()
)


def _length(word: str) -> float:
    """Roughly how long a word takes to say, next to others. Checked against
    the online voices, which report real times: 0.09 s off on average."""
    letters = sum(4 if c.isdigit() else 1 for c in word if c.isalnum())
    vowels = len(re.findall(r"[aeiouy]+", word.lower())) or 1
    length = 1.2 * vowels + 0.6 * letters
    if word.lower().strip(".,!?") in _LIGHT:
        length *= 0.6
    return length * 1.35 if word[-1] in ".,!?" else length


def word_times(text: str, audio, rate: int = _RATE) -> List[List[int]]:
    """``[start_ms, text_offset]`` for each word, worked out from the sound.

    The model does not say when a word begins. But longer words take longer,
    and pauses can be heard, so words are spread over the parts with a voice.
    """
    import numpy as np

    found = [m for m in re.finditer(r"\S+", text) if re.search(r"\w", m.group())]
    step = rate // 100
    count = len(audio) // step
    if not found or not count:
        return []
    level = np.sqrt((audio[: count * step].reshape(count, step) ** 2).mean(axis=1))
    voiced = level > max(1e-4, float(level.max()) * 0.06)
    if not voiced.any():
        return [[0, m.start()] for m in found]

    def spread(words, frames) -> List[List[int]]:
        weights = np.array([_length(m.group()) for m in words])
        begins = np.concatenate([[0.0], np.cumsum(weights)[:-1]]) / weights.sum()
        return [
            [int(frames[min(len(frames) - 1, int(b * len(frames)))]) * 10, m.start()]
            for b, m in zip(begins, words)
        ]

    # Where the text has a comma or full stop and the sound has a pause, the
    # two are matched up, so an error cannot grow along the sentence.
    frames = np.flatnonzero(voiced)
    phrases, current = [], []
    for m in found:
        current.append(m)
        if m.group()[-1] in ",.;:!?\u2026\u2014":
            phrases.append(current)
            current = []
    if current:
        phrases.append(current)
    gaps = np.flatnonzero(np.diff(frames) > 1)
    if len(phrases) > 1 and len(gaps) >= len(phrases) - 1:
        lengths = np.diff(frames)[gaps]
        widest = np.sort(gaps[np.argsort(lengths)[::-1][: len(phrases) - 1]])
        if lengths.max() >= 8:
            parts = np.split(frames, widest + 1)
            # Trust the pauses only if each phrase got a fair share of the time.
            letters = np.array([sum(_length(m.group()) for m in p) for p in phrases])
            share = np.array([len(p) for p in parts], float) / len(frames)
            ratio = share / (letters / letters.sum())
            if ratio.min() > 0.5 and ratio.max() < 2.0:
                return [t for p, f in zip(phrases, parts) for t in spread(p, f)]
    return spread(found, frames)


def to_mp3(audio) -> bytes:
    import av
    import numpy as np

    out = io.BytesIO()
    plain = {"write_xing": "0", "id3v2_version": "0"}  # sound from the first byte
    with av.open(out, "w", format="mp3", options=plain) as box:
        stream = box.add_stream("libmp3lame", rate=_RATE, layout="mono")
        stream.bit_rate = 96_000
        samples = (np.clip(audio, -1, 1) * 32767).astype(np.int16).reshape(1, -1)
        frame = av.AudioFrame.from_ndarray(samples, format="s16p", layout="mono")
        frame.sample_rate = _RATE
        for packet in stream.encode(frame):
            box.mux(packet)
        for packet in stream.encode(None):
            box.mux(packet)
    return out.getvalue()


class Speaker:
    """One model for everybody; sentences are made one after another."""

    def __init__(self, folder: Path, threads: int) -> None:
        self._folder = folder
        self._threads = threads
        self._model = None
        self._styles: dict = {}
        self._loading = threading.Lock()
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="speaker")

    def load(self):
        with self._loading:
            if self._model is None:
                from supertonic import TTS

                self._model = TTS(
                    model="supertonic-2",
                    model_dir=self._folder,
                    auto_download=False,
                    intra_op_num_threads=self._threads,
                )
                self._make("Hello there.", "F1", 1.0)  # the first one is slow
                logger.info("the voices on this PC are ready")
        return self._model

    def _make(self, text: str, voice: str, speed: float):
        if voice not in self._styles:
            self._styles[voice] = self._model.get_voice_style(voice)
        _, odd = self._model.model.text_processor.validate_text(text)
        for character in odd:
            text = text.replace(character, " ")
        sound, _ = self._model.synthesize(
            text, voice_style=self._styles[voice], total_steps=_STEPS, speed=speed, lang="en"
        )
        return sound.reshape(-1)

    def say(
        self, text: str, voice: str, speed: float, higher: float = 0.0
    ) -> Tuple[bytes, List[List[int]]]:
        """``higher`` is in Hz. Runs for a while: call it from ``worker``."""
        import numpy as np

        self.load()
        shift = 1 + higher / _PITCH
        # Played a little faster it sounds higher, so it is spoken slower first.
        sound = self._make(text, voice, max(0.7, min(2.0, speed / shift)))
        if higher:
            at = np.arange(0, len(sound) - 1, shift)
            sound = np.interp(at, np.arange(len(sound)), sound)
        loud = np.flatnonzero(np.abs(sound) > 0.02 * max(1e-6, float(np.abs(sound).max())))
        if not len(loud):
            raise RuntimeError("it made no sound")
        start = max(0, loud[0] - int(_LEAD * _RATE))
        sound = sound[start : loud[-1] + 1]
        heard = sound[np.abs(sound) > 0.05 * np.abs(sound).max()]
        gain = _LOUDNESS / max(1e-6, float(np.sqrt((heard**2).mean())) * 0.8)
        sound = np.tanh(sound * gain * 0.95)  # louder, with the peaks kept soft
        words = word_times(text, sound)
        sound = np.concatenate([sound, np.zeros(int(_TAIL * _RATE))])
        return to_mp3(sound.astype(np.float32)), words


_shared: Optional[Speaker] = None


def get_speaker(settings: Settings) -> Optional[Speaker]:
    global _shared
    if _shared is None:
        folder = Path(settings.local_voice_dir).expanduser()
        found = find_voices(folder if folder.is_absolute() else ROOT / folder)
        if found is None:
            return None
        try:
            import av  # noqa: F401
            import supertonic  # noqa: F401
        except Exception as exc:  # noqa: BLE001 - optional
            logger.warning("the voices on this PC cannot be used: %s", exc)
            return None
        _shared = Speaker(found, settings.local_voice_threads)
    return _shared
