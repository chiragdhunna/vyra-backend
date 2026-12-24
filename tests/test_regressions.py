"""Things that went wrong, or nearly did, on a real phone."""

import asyncio
import math
import struct

import pytest

from app.config import Settings
from app.conversation import SessionHistory
from app.personality import clean_spoken, parse_emotion
from app.providers.base import LLMProvider
from app.realtime import protocol
from app.realtime.session import RealtimeSession, is_noise_transcript
from app.realtime.stt import SttEngine, is_speech
from app.realtime.vad import SPEECH_END, SPEECH_START, VadStream

RATE = 16000


@pytest.fixture()
def anyio_backend():
    return "asyncio"


def tone(ms, amplitude=9000):
    n = RATE * ms // 1000
    return struct.pack(
        f"<{n}h", *[int(amplitude * math.sin(2 * math.pi * 220 * i / RATE)) for i in range(n)]
    )


def silence(ms):
    return b"\x00\x00" * (RATE * ms // 1000)


# ------------------------------------------------------------------ hearing
def test_own_speaker_does_not_interrupt_but_a_person_does():
    vad = VadStream()
    vad.set_barge_mode(True)
    assert vad.feed(tone(4000, 3000)) == []  # their voice, from the speaker
    kinds = [k for k, _ in vad.feed(tone(600, 14000))]
    assert kinds == [SPEECH_START]


def test_quiet_speaker_still_lets_a_person_in():
    vad = VadStream()
    vad.set_barge_mode(True)
    vad.feed(silence(800))
    assert SPEECH_START in [k for k, _ in vad.feed(tone(600))]


def test_endless_noise_is_cut_off_and_then_ignored():
    vad = VadStream(max_utterance_ms=2000)
    events = vad.feed(tone(2300, 2000))
    assert [k for k, _ in events] == [SPEECH_START, SPEECH_END]
    assert vad.feed(tone(3000, 2000)) == []


def test_reset_forgets_half_a_word():
    vad = VadStream()
    vad.feed(tone(400))
    assert vad.in_speech
    vad.reset()
    assert not vad.in_speech and vad.feed(silence(1500)) == []


@pytest.mark.parametrize("text", ["yeah", "Okay.", "hi", "Hey!", "Bye", "thanks", "no"])
def test_short_answers_are_heard(text):
    assert not is_noise_transcript(text)


@pytest.mark.parametrize("text", ["", "you", "um", "Thanks for watching!", "and and and"])
def test_inventions_are_ignored(text):
    assert is_noise_transcript(text)


def test_whisper_confidence_gate():
    def segment(no_speech, logprob):
        return type("S", (), {"no_speech_prob": no_speech, "avg_logprob": logprob})

    assert is_speech(segment(0.09, -0.76))  # a real "yeah"
    assert not is_speech(segment(0.79, -0.71))  # "you", from silence


# ------------------------------------------------------------------- replies
@pytest.mark.parametrize(
    "raw, spoken",
    [
        ("*waves* Hey you!", "Hey you!"),
        ("Kaito: Dinner is **ready** 🍜", "Dinner is ready"),
        ("<think>they seem sad</think>I'm here.", "I'm here."),
        ("<think>never closed", ""),
        ('"Come in."', "Come in."),
        ("2 * 3 is 6, and 4 * 5 is 20.", "2 * 3 is 6, and 4 * 5 is 20."),
        ("First line.\n\nSecond line.", "First line. Second line."),
    ],
)
def test_only_speakable_text_is_spoken(raw, spoken):
    assert clean_spoken(raw, "Kaito") == spoken


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("Yay! [happy]", ("Yay!", "happy")),
        ("Oh no (emotion: sad)", ("Oh no", "sad")),
        ("Nice. [emotion: excited", ("Nice.", "excited")),
        ("I like [most] fruit", ("I like [most] fruit", "neutral")),
        ("Call me (maybe)", ("Call me (maybe)", "neutral")),
    ],
)
def test_fumbled_emotion_tags(raw, expected):
    assert parse_emotion(raw) == expected


def test_user_turns_never_double_up():
    history = SessionHistory()
    history.add_user("so I was thinking")
    history.add_user("about dinner")
    assert [t.content for t in history.turns] == ["so I was thinking about dinner"]
    assert history.awaiting_reply


# ------------------------------------------------------------------- session
class Brain(LLMProvider):
    name = model = "test"

    def __init__(self, delay=0.0, error=None):
        self.delay, self.error, self.asked = delay, error, []

    async def chat(self, messages):
        self.asked.append(messages[-1]["content"])
        await asyncio.sleep(self.delay)
        if self.error:
            raise self.error
        return "Sure thing.\n[emotion: happy]"

    async def chat_stream(self, messages):
        yield ""


class Ears(SttEngine):
    def __init__(self, *lines, delay=0.0):
        self.lines, self.delay = list(lines), delay

    async def transcribe(self, pcm, sample_rate):
        await asyncio.sleep(self.delay)
        return self.lines.pop(0) if self.lines else ""


async def _session(brain, ears, **options):
    sent = []

    async def send(event):
        sent.append(event)

    settings = Settings(
        _env_file=None, vad_engine="energy", tts_provider="device", vad_end_silence_ms=100,
        vad_min_utterance_ms=40, vad_start_ms=40, barge_grace_ms=0,
        echo_tail_seconds=0, greet_on_connect=False, **options.pop("settings", {}),
    )
    session = RealtimeSession(send=send, settings=settings, provider=brain, stt=ears, **options)
    await session.start()
    return session, sent


async def _until(check, seconds=3.0):
    for _ in range(int(seconds / 0.01)):
        if check():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("timed out")


def said(sent):
    return [e["text"] for e in sent if e["type"] == "assistant.say"]


@pytest.mark.anyio
async def test_a_cough_while_thinking_does_not_lose_the_reply():
    brain = Brain(delay=0.3)
    session, sent = await _session(brain, Ears("tell me a story", ""))
    await session.on_audio(tone(300) + silence(200))
    await _until(lambda: brain.asked)
    await session.on_audio(tone(300) + silence(200))  # cough
    await _until(lambda: said(sent))
    assert brain.asked == ["tell me a story"]  # and no second request spent
    await session.close()


@pytest.mark.anyio
async def test_slow_transcription_does_not_block_the_phone():
    session, sent = await _session(Brain(), Ears("hello there", delay=0.5))
    await session.on_audio(tone(300) + silence(200))
    await asyncio.wait_for(session.on_mic_state(False), timeout=0.1)
    await _until(lambda: said(sent))
    await session.close()


@pytest.mark.anyio
async def test_unexpected_brain_crash_still_gets_an_answer():
    session, sent = await _session(Brain(error=KeyError("choices")), Ears())
    await session.on_user_text("hi")
    await _until(lambda: said(sent))
    assert session.state == protocol.SPEAKING
    await session.close()


@pytest.mark.anyio
async def test_own_last_line_is_not_taken_for_the_user():
    session, sent = await _session(Brain(), Ears("sure thing sure thing", "what about lunch"))
    await session.on_user_text("dinner?")
    await _until(lambda: said(sent))
    await session.on_tts_state(False)
    await session.on_audio(tone(300) + silence(200))
    await asyncio.sleep(0.1)
    assert len(said(sent)) == 1
    await session.on_audio(tone(300) + silence(200))
    await _until(lambda: len(said(sent)) == 2)
    await session.close()


@pytest.mark.anyio
async def test_mic_vanishing_mid_word_does_not_silence_them_forever():
    session, sent = await _session(
        Brain(), Ears(), settings={"proactive_idle_seconds": 0.2, "proactive_max_nudges": 1}
    )
    await session.on_audio(tone(300))  # and then nothing at all
    session._last_audio -= 5
    await _until(lambda: said(sent))
    await session.close()


@pytest.mark.anyio
async def test_reconnect_brings_the_conversation_back():
    session, _ = await _session(
        Brain(), Ears(), earlier=[("user", "I have an exam"), ("assistant", "Good luck!")]
    )
    assert [t.content for t in session.history.turns] == ["I have an exam", "Good luck!"]
    await session.close()


# --------------------------------------------------------------------- wire
def test_hostile_or_odd_messages_do_not_end_the_call(make_client):
    client = make_client()
    with client.websocket_connect("/realtime") as ws:
        ws.send_json({
            "type": "session.start", "sample_rate": "loud", "greet": False,
            "client_stt": True, "character": 7, "user_name": None,
            "history": [{"role": "system", "content": "x"}, 5, {"role": "user", "content": None}],
        })
        assert ws.receive_json()["type"] == "session.ready"
        for text in ["[]", "null", "nonsense", '{"type": 5}', '{"type": "user.text", "text": null}',
                     '{"type": "vision.state", "present": true, "eyes_open": null}',
                     '{"type": "vision.state", "eyes_open": "NaN"}',
                     '{"type": "vision.frame", "jpeg_b64": "%%%"}',
                     '{"type": "scene.state", "activity": null}']:
            ws.send_text(text)
        ws.send_bytes(b"\x01")
        ws.send_json({"type": "user.text", "text": "still there?"})
        while ws.receive_json()["type"] != "assistant.say":
            pass


def test_empty_chat_is_refused_clearly(make_client):
    assert make_client().post("/chat", json={"messages": []}).status_code == 422
