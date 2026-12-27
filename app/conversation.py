"""Conversation assembly: system prompt + context + windowed history.

One place decides what the model sees. Used by both the stateless REST
endpoints (history arrives with the request) and realtime sessions
(history lives in the session).
"""

from collections import deque
from typing import Deque, List, Optional

from .characters import get_character
from .personality import compact_prompt, system_prompt
from .providers.base import Message
from .schemas import ChatTurn, VisionContext


def context_note(
    user_name: Optional[str] = None,
    vision: Optional[VisionContext] = None,
    activity: Optional[str] = None,
    glimpse: Optional[str] = None,
    seen: Optional[str] = None,
    cut_in: Optional[str] = None,
    blind: bool = False,
    opened: Optional[str] = None,
) -> str:
    """A short situational note appended to the system prompt."""
    lines = []
    if user_name:
        lines.append(f"Your friend's name is {user_name}.")
    if glimpse:
        lines.append(
            "Camera glimpse (what you can currently see): "
            f"{glimpse} — use it naturally when relevant; don't narrate it."
        )
    if seen:
        lines.append(seen)
    elif vision is not None:
        if vision.present and vision.smiling:
            lines.append("Camera sense: your friend is here right now, and they're smiling.")
        elif vision.present:
            lines.append("Camera sense: your friend is here right now.")
        else:
            lines.append("Camera sense: you can't see your friend at the moment.")
    if blind:
        lines.append(
            "You have no picture of your friend right now. Never say or hint at "
            "where they are, what they are doing, wearing or holding, or how they "
            "look, unless they told you. Do not mention this either; just talk. "
            "Only if they ask what you see, say you can't see them."
        )
    if activity:
        lines.append(f"In your room right now you are {activity}.")
    if cut_in:
        lines.append(cut_in)
    if opened:
        lines.append(
            f'You already began this reply out loud with "{opened}" Carry straight '
            "on from there. Do not say those words again and do not greet them."
        )
    return "\n".join(lines)


def build_messages(
    turns: List[ChatTurn],
    user_name: Optional[str] = None,
    vision: Optional[VisionContext] = None,
    max_history_turns: int = 24,
    extra_instruction: Optional[str] = None,
    character_id: Optional[str] = None,
    activity: Optional[str] = None,
    glimpse: Optional[str] = None,
    picture: Optional[str] = None,
    asked_to_look: bool = False,
    seen: Optional[str] = None,
    cut_in: Optional[str] = None,
    blind: bool = False,
    opened: Optional[str] = None,
) -> List[Message]:
    """Assemble the provider payload from history + context."""
    character = get_character(character_id)
    system, compact = system_prompt(character), compact_prompt(character)
    note = context_note(user_name, vision, activity, glimpse, seen, cut_in, blind, opened)
    if note:
        system = f"{system}\nContext:\n{note}"
        compact = f"{compact}\n{note}"

    window = turns[-max_history_turns:] if max_history_turns > 0 else turns

    # Greetings and proactive nudges arrive as an extra instruction. It goes
    # last, as a note about the present moment: buried in the system prompt,
    # small models overlook it and simply say their previous line again.
    messages: List[Message] = [
        {"role": "system", "content": system, "compact": compact}
    ]
    for turn in window:
        messages.append({"role": turn.role, "content": turn.content})
    if extra_instruction and not window:
        messages.append({"role": "user", "content": extra_instruction})
    elif extra_instruction:
        messages.append(
            {
                "role": "user",
                "content": f"(A note to you, not something they said: {extra_instruction} "
                "Say something new. Never repeat a line you already said.)",
            }
        )
    if picture:
        # Only the newest message carries a picture; old ones would mislead.
        if messages[-1]["role"] != "user":
            messages.append({"role": "user", "content": "(They have not said anything.)"})
        messages[-1]["image"] = picture
        messages[-1]["look"] = asked_to_look
        # If nobody can look, own up only where it matters; otherwise the
        # apology creeps into answers that never needed eyes.
        messages[-1]["admit"] = asked_to_look or bool(extra_instruction)
    return messages


class SessionHistory:
    """Bounded rolling history for a realtime session."""

    def __init__(self, max_turns: int = 24) -> None:
        self._turns: Deque[ChatTurn] = deque(maxlen=max(2, max_turns))

    def add_user(self, text: str) -> None:
        # Carrying on after a pause is one thought, and some models refuse
        # two user messages in a row.
        if self._turns and self._turns[-1].role == "user":
            text = f"{self._turns.pop().content} {text}"
        self._turns.append(ChatTurn(role="user", content=text))

    def add_assistant(self, text: str) -> None:
        # Picking up where they were cut off is still the same turn.
        if self._turns and self._turns[-1].role == "assistant":
            before = self._turns[-1].content
            if before.endswith("..."):
                self._turns.pop()
                text = f"{before[:-3].rstrip()} {text}"
        self._turns.append(ChatTurn(role="assistant", content=text))

    def cut_short(self, heard: str) -> None:
        """They talked over the last reply, so only part of it was heard."""
        if self._turns and self._turns[-1].role == "assistant":
            self._turns.pop()
            if heard:
                self.add_assistant(f"{heard}...")

    def say_more(self, text: str) -> None:
        """The reply being spoken has got longer; ``text`` is all of it."""
        if self._turns and self._turns[-1].role == "assistant":
            self._turns.pop()
        self._turns.append(ChatTurn(role="assistant", content=text))

    @property
    def awaiting_reply(self) -> bool:
        return bool(self._turns) and self._turns[-1].role == "user"

    @property
    def turns(self) -> List[ChatTurn]:
        return list(self._turns)

    @property
    def user_turn_count(self) -> int:
        return sum(1 for t in self._turns if t.role == "user")
