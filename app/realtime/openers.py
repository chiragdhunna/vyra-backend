"""The little words people start with while they work out what to say.

Making a new sentence and its voice takes a second or two, however it is done.
Nobody waits that long in silence: they say "Oh no." or "Hmm, let me think."
at once and carry on from there. These are recorded beforehand, in each
character's own voice, so they can be said the moment you stop talking.
"""

import re
from typing import Dict, List, Sequence, Tuple

_LINES: Dict[str, Tuple[str, Sequence[str]]] = {
    # kind: (mood, what to say)
    "hello": ("happy", ("Hey!", "Oh, hey!", "Hey, you.")),
    "here": ("happy", ("Yep, I'm here.", "Yeah, hey!", "Yep!")),
    "act": ("happy", ("Okay, okay!", "Ha, alright.", "Ooh, okay.")),
    "stop": ("neutral", ("Okay, sure.", "Oh, sorry.", "Alright.")),
    "heavy": ("caring", ("Oh no.", "Aw, hey.", "Oh, that's rough.")),
    "good": ("excited", ("Oh, nice!", "Wait, really?", "Ooh, I love that.")),
    "question": ("thinking", ("Hmm, let me think.", "Ooh, okay, so.", "Well, okay.")),
    "other": ("neutral", ("Mm, okay.", "Oh, right.", "Ah, I see.", "Hm, yeah.", "Oh, okay.")),
}
LOOKING = (
    "Hang on, let me see.",
    "Hold on, let me look properly.",
    "Wait, let me have a look.",
)
# Asked to look with no picture to look at. Never left to a model: a small one
# will happily admire a shirt it cannot see.
BLIND = (
    "I can't see you right now. Is your camera on?",
    "Hmm, I can't actually see you at the moment. Tell me?",
    "I can't see you just now, so you'll have to tell me.",
)
_KINDS = (
    ("stop", r"^\W*(?:no|wait|stop|never ?mind|hold on|hang on|quiet)\b"),
    ("here", r"\b(?:can|do) you hear me\b|\bare you (?:there|here|listening)\b"),
    ("heavy", r"\b(?:tired|exhausted|sad|sick|ill|upset|stress\w*|anxious|worried|lonely|hurts?|"
              r"cry\w*|died|lost|failed|fired|awful|terrible|horrible|bad day|not (?:good|great|okay|well))\b"),
    ("good", r"\b(?:won|passed|promot\w+|excited|amazing|awesome|got (?:the|a|my) (?:job|offer)|"
             r"finally|birthday|great news|so happy)\b"),
    ("hello", r"^\W*(?:hi|hey|hello|good (?:morning|evening|afternoon))\b(?:\W+\w+){0,2}\W*$"),
    ("question", r"\?\s*$|^\W*(?:what|why|how|when|where|who|which|tell me|do you|can you|could you)\b"),
)


def kind_of(heard: str) -> str:
    text = heard.replace("\u2019", "'")
    for kind, pattern in _KINDS:
        if re.search(pattern, text, re.IGNORECASE):
            return kind
    return "other"


def openers(heard: str, act: bool = False) -> List[Tuple[str, str]]:
    """``(words, mood)`` that fit what was just said."""
    mood, lines = _LINES["act" if act else kind_of(heard)]
    return [(line, mood) for line in lines]


def everything() -> List[Tuple[str, str]]:
    lines = [(line, mood) for mood, lines in _LINES.values() for line in lines]
    return lines + [(line, "thinking") for line in LOOKING + BLIND]


def without_repeat(opener: str, sentence: str) -> str:
    """``sentence`` minus an opening that says ``opener`` over again."""
    first = re.match(r"\w+", opener)
    if not first:
        return sentence
    again = re.match(
        rf"\W*(?:{re.escape(opener.rstrip('.!?'))}|{first.group()}+)\b(?:,? (?:no|you|wow|okay|right))?\s*[,.!?\u2026-]+\s*",
        sentence, re.IGNORECASE,
    )
    rest = sentence[again.end():] if again else sentence
    return rest[:1].upper() + rest[1:] if re.search(r"\w", rest) else sentence
