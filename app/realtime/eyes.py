"""Watching a friend on a call: what they are doing now, and what changed.

A single picture answers "what is this?". Knowing someone means following
along: they were typing, now they are eating, a minute ago they looked fed up.
The journal keeps that thread for the length of the call, in words only; the
pictures themselves are thrown away as soon as they have been looked at.
"""

import json
import re
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional

# What the model says is sorted here, by its words, into a fixed list. Small
# models describe a scene well but choose from a menu badly, and they word the
# same scene differently each time, which must not look like something new.
# First match wins, so the more telling things come first.
_KINDS = (
    ("asleep", r"\b(?:asleep|sleeping|napping)\b"),
    ("eating", r"\b(?:eat(?:s|ing)?|biting|chewing|snacking|taking a bite)\b"),
    ("drinking", r"\b(?:drink(?:s|ing)|sipping|taking a sip)\b"),
    ("brushing their teeth", r"\bbrushing (?:\w+ )?teeth\b"),
    ("getting ready", r"\b(?:make-?up|lipstick|mascara|shaving|(?:brushing|combing|drying|styling|tying|fixing) (?:\w+ ){0,2}hair)\b"),
    ("dancing", r"\bdanc(?:e|es|ing)\b"),
    ("exercising", r"\b(?:exercis\w+|stretching|yoga|push-?ups?|squats?|dumb-?bells?|lifting weights|working out|jogging|running|skiing|cycling|doing sport)\b"),
    ("playing music", r"\bplaying (?:the |a |an )?(?:\w+ )?(?:guitar|piano|keyboard|violin|ukulele|drums?|flute)\b"),
    ("playing a game", r"\b(?:game ?pad|controller|playing (?:a |the )?(?:video )?games?|gaming|cards|chess)\b"),
    ("cooking", r"\b(?:cook(?:s|ing)|chopping|stirring|frying|baking)\b"),
    ("cleaning up", r"\b(?:sweeping|mopping|vacuum\w*|washing (?:the )?(?:dishes|up)|folding|tidying|cleaning)\b"),
    ("reading", r"\b(?:reading|open book|holding (?:a |an |up a )?(?:\w+ )?(?:book|magazine|newspaper))\b"),
    ("writing or drawing", r"\b(?:writing|drawing|sketching|painting|taking notes)\b"),
    ("waving", r"\b(?:wav(?:es|ing)|thumbs[- ]up|peace sign|making (?:a |the )?(?:\w+ )?(?:gesture|sign))\b"),
    ("using a phone", r"\b(?:phone|smartphone|cellphone|texting)\b"),
    ("using a computer", r"\b(?:typing|laptop|computer|keyboard)\b"),
    ("talking to someone else", r"\b(?:talking|speaking|chatting) (?:to|with) (?:another|someone|a (?:man|woman|friend|child|person))\b"),
    ("playing with a pet", r"\b(?:petting|(?:holding|hugging|playing with) (?:a |the |an |their )?(?:\w+ )?(?:cat|dog|puppy|kitten|rabbit|bird))\b"),
    ("lying down", r"\b(?:lying|laying|reclining|in bed)\b"),
    ("showing you something", r"\b(?:holding up|showing|holding \w+(?: \w+){0,5} (?:up )?(?:to|towards?) the camera)\b"),
    ("moving around", r"\b(?:walking|standing up|leaving)\b"),
)
_KINDS = tuple((kind, re.compile(words, re.IGNORECASE)) for kind, words in _KINDS)
FACING = "just facing you"
AWAY = "away from the camera"
# Not the moment to start a conversation.
BUSY = {"asleep", "talking to someone else"}
_NOBODY = re.compile(
    r"\b(?:no(?:body| one| person| people)\b.{0,40}(?:visible|seen|present|there|in (?:the|this))|"
    r"(?:empty|vacant) (?:room|chair|scene|bed|desk)|no (?:person|people)\b)",
    re.IGNORECASE,
)
# Said of things that are *not* happening.
_DENIED = re.compile(
    r"\b(?:not|no|nothing|without|isn't|aren't)\b[^,.;]*", re.IGNORECASE
)
_MOODS = (
    ("laughing", r"\blaugh\w*"),
    ("tearful", r"\b(?:cry\w*|tears?|tearful|weeping)\b"),
    ("tired", r"\b(?:tired|sleepy|exhausted|yawn\w*|drowsy|weary|fatigued?)\b"),
    ("sad", r"\b(?:sad\w*|unhappy|upset|down(?:cast)?|gloomy|frown\w*|disappointed)\b"),
    ("angry", r"\b(?:angry|anger|annoyed|furious|irritated|scowl\w*)\b"),
    ("worried", r"\b(?:worr\w+|concern\w*|anxious|stress\w*|tense|nervous|distress\w*)\b"),
    ("surprised", r"\b(?:surpris\w+|shock\w*|astonish\w*|amazed)\b"),
    ("bored", r"\b(?:bored|boredom|uninterested|disinterested)\b"),
    ("confused", r"\b(?:confus\w+|puzzled)\b"),
    ("happy", r"\b(?:smil\w+|happy|happiness|joy\w*|cheerful|grin\w*|delight\w*|pleased)\b"),
    ("focused", r"\b(?:focus\w*|concentrat\w*|serious|intent\w*|thoughtful)\b"),
)
_MOODS = tuple((mood, re.compile(words, re.IGNORECASE)) for mood, words in _MOODS)
# Worth a remark when it lasts. The rest is just a face at rest.
_TELLING_MOODS = {"laughing", "tearful", "sad", "tired", "worried", "surprised", "angry", "bored"}
_QUICK = {"showing you something", "waving"}  # over before a second look

_TEXT = {"type": "string", "maxLength": 220}
SCHEMA = {
    "type": "object",
    "properties": {"sight": _TEXT, "face": {"type": "string", "maxLength": 90}},
    "required": ["sight", "face"],
}

PROMPT = (
    "Look at this live picture of a person on a video call. Describe only what "
    'is clearly visible. Answer as JSON. "sight": one full sentence saying what '
    "the person is doing, what is in their hands and where they are. If no "
    'person is visible, say "Nobody is there". "face": a few words on their '
    "facial expression."
)


def sort_activity(sight: str) -> str:
    if _NOBODY.search(sight) or "nobody is there" in sight.lower():
        return AWAY
    sight = _DENIED.sub(" ", sight)
    return next((kind for kind, words in _KINDS if words.search(sight)), FACING)


def sort_mood(face: str) -> str:
    face = _DENIED.sub(" ", face)
    return next((mood for mood, words in _MOODS if words.search(face)), "neutral")


@dataclass
class Seen:
    doing: str  # the model's own sentence
    activity: str
    mood: str
    at: float = 0.0

    @property
    def present(self) -> bool:
        return self.activity != AWAY


_SUBJECT = re.compile(
    r"^(?:in (?:the|this) (?:picture|image)[, ]+)?(?:the|a|an|one)\s+(?:\w+[ -]){0,3}?"
    r"(?:person|man|woman|boy|girl|individual|lady|guy)\b(?:'s)?",
    re.IGNORECASE,
)


def parse_seen(raw: str) -> Optional[Seen]:
    try:
        data = json.loads(raw)
        sight = re.sub(r"\s+", " ", str(data["sight"])).strip()
        face = str(data.get("face") or "")
    except (ValueError, KeyError, TypeError, AttributeError):
        return None
    if not re.search(r"\w", sight):
        return None
    # "A woman with ... is" would tell the brain things nobody should assume.
    sight = _SUBJECT.sub("Your friend", sight, count=1)
    return Seen(sight.rstrip(". "), sort_activity(sight), sort_mood(face), time.monotonic())


def _ago(seconds: float) -> str:
    if seconds < 90:
        return "a moment ago"
    minutes = round(seconds / 60)
    return f"about {minutes} minutes ago" if minutes > 1 else "a minute ago"


class Journal:
    """What they have been up to since the call began."""

    def __init__(self, keep: int = 8) -> None:
        self._past: Deque[Seen] = deque(maxlen=keep)  # one entry per change
        self.now: Optional[Seen] = None
        self._maybe: Optional[Seen] = None
        self._mood = "neutral"
        self._maybe_mood = ""
        self._mood_since = 0.0

    def add(self, seen: Seen) -> Optional[str]:
        """Take in one look. Returns what just changed, once it is certain."""
        news = self._activity_change(seen) or self._mood_change(seen)
        self.now = seen
        return news

    def _activity_change(self, seen: Seen) -> Optional[str]:
        last = self._past[-1] if self._past else None
        if last is None:
            self._past.append(seen)
            return None
        if seen.activity == last.activity:
            self._maybe = None
            return None
        # One odd look is often a mistake, so wait for a second opinion.
        certain = self._maybe is not None and self._maybe.activity == seen.activity
        if not certain and seen.activity not in _QUICK:
            self._maybe = seen
            return None
        self._maybe = None
        self._past.append(seen)
        if seen.activity in (FACING, AWAY):
            return None  # going back to normal is not news
        return f"A moment ago they were {last.activity}. Now: {seen.doing}."

    def _mood_change(self, seen: Seen) -> Optional[str]:
        if seen.mood != self._maybe_mood:
            self._maybe_mood, self._mood_since = seen.mood, seen.at
            return None
        if seen.mood == self._mood:
            return None
        self._mood = seen.mood
        if seen.mood in _TELLING_MOODS and seen.present:
            return f"Their face changed: they look {seen.mood}."
        return None

    def fresh(self, max_age: float = 25.0) -> Optional[Seen]:
        if self.now and time.monotonic() - self.now.at <= max_age:
            return self.now
        return None

    def note(self) -> Optional[str]:
        """What to know before speaking, in plain words."""
        seen = self.fresh()
        if seen is None:
            return None
        if not seen.present:
            lines = ["Right now you can't see them; they have left the picture."]
        else:
            lines = [f"What you can see right now: {seen.doing}."]
            if seen.mood != "neutral":
                lines.append(f"They look {seen.mood}.")
            lines.append(
                "That is everything you can see. Never add objects, places or "
                "actions that are not in it."
            )
        now = time.monotonic()
        earlier: List[str] = []
        for old, following in zip(self._past, list(self._past)[1:]):
            if old.activity not in (FACING, seen.activity):
                earlier.append(f"until {_ago(now - following.at)} they were {old.activity}")
        if earlier:
            lines.append("Earlier in this call: " + "; ".join(earlier[-3:]) + ".")
        return " ".join(lines)

