"""Turning a reply into speech while it is still being written.

People start talking before they know how the sentence ends. Waiting for the
whole answer, and then for all of its audio, is the pause that makes a voice
call feel like a machine; one sentence at a time, that pause mostly goes.
"""

import re
from typing import List, Optional

from ..acts import parse_act
from ..personality import clean_spoken, parse_emotion, EMOTIONS

_TAG = re.compile(r"[\[(]\s*(emotion|tag|mood|do)\s*[:=]\s*([a-zA-Z ]+?)\s*[\])]", re.IGNORECASE)
# Small models garble the tag: "[happy]", "[sad: caring]", "[yep: excited]".
# Whatever is in square brackets, it was never meant to be said.
_BARE = re.compile(r"\[([^\[\]]{0,60})\]")
_END = re.compile(r"[.!?\u2026]+[\"'\u201d\u2019)]*(?=\s)")
_SHORT_FORMS = re.compile(r"\b(?:mr|mrs|ms|dr|st|vs|etc|e\.g|i\.e|a\.m|p\.m|no)\.$", re.IGNORECASE)
_SHORTEST = 18  # characters; "Oh no." alone would sound clipped


class Sentences:
    """Feed it the model's text as it arrives; take whole sentences out."""

    def __init__(self, name: str = "") -> None:
        self._name = name
        self._text = ""
        self.emotion: Optional[str] = None
        self.act: Optional[str] = None
        self._first = True

    def feed(self, delta: str) -> List[str]:
        self._text += delta
        return self._take(final=False)

    def finish(self) -> List[str]:
        return self._take(final=True)

    def _note(self, match: "re.Match[str]") -> str:
        kind, value = match.group(1).lower(), match.group(2).strip().lower()
        if kind != "do":
            if value in EMOTIONS:
                self.emotion = value
        else:
            _, act = parse_act(f"[do: {value}]")
            self.act = act or self.act
        return ""

    def _note_bare(self, match: "re.Match[str]") -> str:
        for word in re.findall(r"[a-z]+", match.group(1).lower()):
            if word in EMOTIONS:
                self.emotion = word
        return ""

    def _take(self, final: bool) -> List[str]:
        if "<think>" in self._text:
            if "</think>" not in self._text:
                if final:
                    self._text = ""
                return []
            self._text = re.sub(r"<think>.*?</think>", "", self._text, flags=re.DOTALL)
        self._text = _TAG.sub(self._note, self._text)
        self._text = _BARE.sub(self._note_bare, self._text)
        ready, held = self._text, ""
        if not final:
            # Something in brackets may be a tag that has only half arrived.
            opened = max(ready.rfind("["), ready.rfind("<"))
            if opened >= 0 and len(ready) - opened < 40:
                ready, held = ready[:opened], ready[opened:]
        else:
            # Small models fumble it: "[happy]", or a tag cut off at the end.
            ready, loose = parse_emotion(ready)
            if loose != "neutral":
                self.emotion = self.emotion or loose
        out, start = [], 0
        for match in _END.finditer(ready):
            piece = ready[start : match.end()]
            if len(piece.strip()) < _SHORTEST or _SHORT_FORMS.search(piece):
                continue
            out.append(piece)
            start = match.end()
        rest = ready[start:]
        if final:
            if out and 0 < len(rest.strip()) < _SHORTEST:
                out[-1] += rest
            else:
                out.append(rest)
            self._text = ""
        else:
            self._text = rest + held
        cleaned = []
        for piece in out:
            piece = clean_spoken(piece, self._name if self._first else "")
            if re.search(r"\w", piece):
                cleaned.append(piece)
                self._first = False
        return cleaned


# How a mood sounds: slower and lower when heavy, quicker when bright.
_DELIVERY = {
    "excited": (8, 6),
    "happy": (4, 3),
    "surprised": (5, 5),
    "thinking": (-6, 0),
    "caring": (-7, -2),
    "sad": (-11, -5),
    "cry": (-14, -6),
    "angry": (4, -4),
}


def delivery(rate: str, pitch: str, emotion: Optional[str]) -> "tuple[str, str]":
    """The character's usual rate and pitch, coloured by how they feel."""
    faster, higher = _DELIVERY.get(emotion or "", (0, 0))
    base_rate = int(re.sub(r"[^-\d]", "", rate) or 0)
    base_pitch = int(re.sub(r"[^-\d]", "", pitch) or 0)
    return f"{base_rate + faster:+d}%", f"{base_pitch + higher:+d}Hz"


def shift(emotion: Optional[str]) -> "tuple[int, int]":
    """The same colouring as numbers: per cent faster, Hz higher."""
    return _DELIVERY.get(emotion or "", (0, 0))


_KBITS = {
    True: (0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320),  # MPEG-1
    False: (0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160),
}


def mp3_ms(audio: bytes) -> float:
    """How long a constant-rate MP3 plays. The online voices are 48 kbit/s,
    those made here 96; the first frame says which."""
    rate = 48
    if len(audio) > 3 and audio[0] == 0xFF and audio[1] & 0xE0 == 0xE0 and audio[2] >> 4 < 15:
        rate = _KBITS[audio[1] >> 3 & 3 == 3][audio[2] >> 4] or 48
    return len(audio) * 8 / rate
