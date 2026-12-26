"""The `/realtime` websocket protocol.

Transport
---------
* **Text frames** — JSON events, ``{"type": ..., ...}`` both directions.
* **Binary frames** — raw microphone audio, PCM16 little-endian mono at the
  sample rate announced in ``session.start`` (16 kHz recommended).

Client → server events
----------------------
``session.start``   {user_name?, sample_rate=16000, greet=true, client_stt=false}
``vision.state``    {present: bool, smiling: bool}   (on-device ML Kit labels)
``user.text``       {text}      final transcript when the CLIENT does STT
``tts.state``       {playing: bool, id?}   the voice started / finished line ``id``
``session.start`` may carry ``history`` [{role, content}] after a reconnect.
``mic.state``       {muted: bool}
``scene.state``     {activity: str}   what the character is doing on screen
``ping``            {}
``vision.frame``    {jpeg_b64}   one small camera picture
``session.start`` may carry ``can_stream: true``: lines then arrive sentence by
sentence. Each ``assistant.audio`` has ``part`` (0, 1, ...), ``at`` (where its text
starts in the line). ``tts.state`` still reports the line as a whole.
``session.start`` may carry ``can_hold: true``: the app understands
``tts.hold`` and ``tts.resume``.

Server → client events
----------------------
``session.ready``   {provider, model, stt: "server"|"client", version}
``state``           {value: "listening"|"thinking"|"speaking"|"idle"}
``user.final``      {text}                    what the server heard (server STT)
``assistant.say``   {id, text, emotion, proactive: bool}  speak this + animate
``assistant.audio`` {id, format, audio_b64, words}   neural voice; words = [[ms, text offset]]
``tts.interrupt``   {id}                      barge-in: stop speaking NOW
``tts.hold``        {id}   maybe they are talking: pause the voice
``tts.resume``      {id}   false alarm: carry on from the same place
``scene.do``        {activity}   act this out now (dance, cook, ..., stop)
``vision.look``     {}   send one camera picture now
``assistant.more``  {id, text, emotion}   the same line goes on; ``text`` is all of it so far
``assistant.end``   {id}   no more audio is coming for this line
``error``           {message}
``pong``            {}
"""

from typing import Any, Dict

# States
LISTENING = "listening"
THINKING = "thinking"
SPEAKING = "speaking"
IDLE = "idle"


def event(type_: str, **fields: Any) -> Dict[str, Any]:
    payload = {"type": type_}
    payload.update(fields)
    return payload
