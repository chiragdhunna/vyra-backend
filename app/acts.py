"""Things a character can act out in their room when asked: "dance for me".

Plain requests are recognised here, so they start at once. For anything worded
more loosely the model may add a hidden ``[do: X]`` tag to its reply.
Names match the app's ``Activity`` enum; ``stop`` ends whatever they are doing.
"""

import re
from typing import Optional, Tuple

ACTS = {
    "dance": "dancing because your friend asked you to",
    "cook": "cooking at the stove",
    "chop": "chopping vegetables",
    "tea": "having a warm drink by the window",
    "study": "studying at your desk",
    "laptop": "working on your laptop",
    "read": "reading a book on the sofa",
    "game": "playing a video game on the sofa",
    "sketch": "sketching in your pad",
    "phone": "scrolling on your phone",
    "water": "watering your plants",
    "gaze": "looking out of the window",
    "stretch": "stretching",
    "train": "practising training forms",
    "nap": "dozing on the sofa",
    "stop": "standing in the middle of your room, facing your friend",
}

_TAG = re.compile(r"\[\s*do\s*:\s*([a-zA-Z]+)\s*\]", re.IGNORECASE)
_DANCE = r"\b(?:danc(?:e|ing)|dans)\b(?!\s+(?:class|school|floor|music|teacher|practice|lesson|studio|show|video)\w*)"
_ASKED = re.compile(
    r"(?:^(?:\W*(?:hey|hi|hello|yo|ok|okay|so|well|alright|oh|come on|"
    r"vyra|kaito|mirei|sora|taren)\b\W*){0,3}|\b(?:can|could|will|would|want|wanna|see|show|please|let'?s|start|keep|try|go|now|and you|just)\b"
    rf"[^.?!]{{0,30}}?){_DANCE}",
    re.IGNORECASE,
)
_SOMEONE_ELSE = re.compile(
    r"\b(?:i|she|he|they|we|my|his|her|their|people)\b(?:\s+\w+){0,4}\s+danc", re.IGNORECASE
)
# Said to someone, however the rest of it was heard: "He, dans for me."
_FOR_ME = re.compile(rf"{_DANCE}\s+(?:for|with)\s+(?:me|us)\b", re.IGNORECASE)
_SEE_YOU = re.compile(r"\b(?:see|watch|make|want|like)\s+(?:you|u)\b", re.IGNORECASE)
_NO_MORE = re.compile(
    r"\b(?:stop|quit|enough|no more|don'?t|do not|never)\b[^.?!]{0,20}\bdanc", re.IGNORECASE
)


def requested_act(text: str) -> Optional[str]:
    """What this sentence plainly asks the character to do, if anything."""
    text = text.strip().replace("\u2019", "'")
    if _NO_MORE.search(text):
        return "stop"
    if _SOMEONE_ELSE.search(text) and not _SEE_YOU.search(text):
        return None
    return "dance" if _ASKED.search(text) or _FOR_ME.search(text) else None


def parse_act(raw: str) -> Tuple[str, Optional[str]]:
    """Take any ``[do: X]`` tags out of a reply."""
    names = [m.group(1).lower() for m in _TAG.finditer(raw)]
    return _TAG.sub("", raw), next((n for n in names if n in ACTS), None)
