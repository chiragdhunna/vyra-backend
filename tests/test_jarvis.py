"""Hearing quiet voices, being talked over, seeing, and doing as asked."""

import asyncio
import base64
import json

import httpx
import pytest

from app.acts import parse_act, requested_act
from app.conversation import build_messages
from app.providers.base import UNSEEN, wire_messages
from app.providers.openrouter import OpenRouterProvider
from app.realtime import protocol
from app.realtime.ears import build_detector
from app.realtime.session import RealtimeSession, echoes, needs_eyes, sounds_unfinished
from app.realtime.tts import FakeTts
from app.realtime.vad import SPEECH_END, SPEECH_START, VadStream
from app.config import Settings
from app.schemas import ChatTurn
from app.starters import starter_instruction

from test_regressions import Brain, Ears, _until, anyio_backend, said, silence, tone  # noqa: F401

JPEG = base64.b64encode(b"\xff\xd8\xff\xe0 a tiny picture").decode()


# --------------------------------------------------------------- understanding
@pytest.mark.parametrize("text", [
    "Can you dance for me?", "dance", "Dance for me!", "and you dance.", "Please dance",
    "I want to see you dance", "Let's dance", "Start dancing now", "Could you do a little dance",
    "Hey, dance for me.", "Okay so dance!", "Vyra, dance with me", "Hey Sora, dance", "He, Dans for me.",
])
def test_asked_to_dance(text):
    assert requested_act(text) == "dance"


@pytest.mark.parametrize("text", [
    "I can dance", "She will go to dance class", "My sister likes to dance",
    "What should I cook?", "tell me about your day", "I started dance lessons", "She will dance with me", "He danced for me",
])
def test_not_asked_to_dance(text):
    assert requested_act(text) is None


@pytest.mark.parametrize("text", ["stop dancing", "Okay, don\u2019t dance", "no more dancing please"])
def test_asked_to_stop(text):
    assert requested_act(text) == "stop"


def test_do_tags_never_reach_the_voice():
    assert parse_act("On it! [do: cook]") == ("On it! ", "cook")
    assert parse_act("Hm [do: explode]") == ("Hm ", None)


@pytest.mark.parametrize("text", [
    "What am I doing?", "what am i doing right now", "How do I look?", "Can you see me?",
    "What's this?", "What am I holding in my hand", "Look at my shirt", "Do I look tired?",
    "guess what I'm wearing", "how many fingers am I holding up",
])
def test_questions_for_the_eyes(text):
    assert needs_eyes(text)


@pytest.mark.parametrize("text", ["Tell me a story", "What is the capital of France?", "I had lunch"])
def test_questions_not_for_the_eyes(text):
    assert not needs_eyes(text)


def test_pauses_mid_thought():
    assert sounds_unfinished("I went there and") and sounds_unfinished("So, um...")
    assert not sounds_unfinished("I went there.") and not sounds_unfinished("What is this?")


def test_own_words_coming_back():
    line = "You said wait, stop. Tell me more?"
    assert echoes("He said", line) and echoes("Tell me more.", line)
    assert not echoes("What about lunch", line) and not echoes("no", line)
    assert not echoes("", line) and not echoes("hello", "")


# --------------------------------------------------------------------- hearing
def neural(**options):
    """A detector that calls any sound speech, however faint."""
    return VadStream(frame_ms=32, detector=lambda f: float(any(f)), **options)


def test_faint_speech_counts():
    kinds = [k for k, _ in neural().feed(silence(300) + tone(600, 60) + silence(1000))]
    assert kinds == [SPEECH_START, SPEECH_END]
    assert VadStream().feed(silence(300) + tone(600, 60) + silence(1000)) == []


def test_the_first_syllable_is_kept():
    vad = neural(pre_roll_ms=480)
    _, end = vad.feed(silence(600) + tone(400, 800) + silence(1000))
    assert end[1].lstrip(b"\x00")[:2] != b"" and len(end[1]) >= len(tone(400) + silence(300))


def test_echo_is_learned_once_then_interrupting_works_at_once():
    vad = neural(barge_start_ms=160, barge_grace_ms=1200)
    vad.set_barge_mode(True)
    assert vad.feed(tone(4000, 2000)) == []
    vad.set_barge_mode(False)
    vad.set_barge_mode(True)
    assert [k for k, _ in vad.feed(tone(500, 6000))] == [SPEECH_START]


def test_a_false_alarm_raises_the_bar():
    vad = neural(barge_start_ms=160, barge_grace_ms=0)
    vad.set_barge_mode(True)
    assert vad.feed(tone(500, 2000))
    vad.false_alarm()
    assert vad.feed(tone(2000, 2000)) == []


def test_real_detector_ignores_silence_and_tones():
    pytest.importorskip("faster_whisper")
    detector = build_detector("neural", 16000)
    assert detector is not None
    assert max(detector(silence(32)) for _ in range(40)) < 0.5
    assert build_detector("neural", 44100) is None and build_detector("energy", 16000) is None


# ---------------------------------------------------------------- talking over
class Voice(FakeTts):
    async def synthesize(self, text, words=None, emotion=None):
        words.extend([i * 100, at] for i, at in enumerate([0, 5]))
        return b"mp3"


class Seeing(Brain):
    can_see = True

    async def chat(self, messages):
        self.last = messages
        return await super().chat(messages)


async def call(brain, ears, **settings):
    sent = []

    async def send(event):
        sent.append(event)

    options = dict(
        _env_file=None, vad_engine="energy", vad_end_silence_ms=100, vad_min_utterance_ms=40,
        vad_start_ms=40, vad_pre_roll_ms=40, barge_grace_ms=0, barge_min_ms=60,
        echo_tail_seconds=0, greet_on_connect=False,
    )
    options.update(settings)
    session = RealtimeSession(
        send=send, settings=Settings(**options), provider=brain, stt=ears, tts=Voice(), can_hold=True
    )
    await session.start()
    return session, sent


async def speaking(session, sent):
    await session.on_user_text("hello")
    await _until(lambda: any(e["type"] == "assistant.audio" for e in sent))
    await session.on_tts_state(True, session._say_id)


def kinds(sent):
    return [e["type"] for e in sent if e["type"].startswith("tts.")]


@pytest.mark.anyio
async def test_a_cough_only_pauses_them():
    session, sent = await call(Brain(), Ears(""))
    await speaking(session, sent)
    await session.on_audio(tone(200) + silence(600))
    await _until(lambda: "tts.resume" in kinds(sent))
    assert kinds(sent) == ["tts.hold", "tts.resume"]
    assert session.state == protocol.SPEAKING
    await session.close()


@pytest.mark.anyio
async def test_a_short_stop_stops_them():
    session, sent = await call(Brain(), Ears("Wait, stop."))
    await speaking(session, sent)
    await session.on_audio(tone(200) + silence(600))
    await _until(lambda: len(said(sent)) == 2)
    assert kinds(sent) == ["tts.hold", "tts.interrupt"]
    await session.close()


@pytest.mark.anyio
async def test_talking_on_stops_them_before_you_finish():
    session, sent = await call(Brain(), Ears())
    await speaking(session, sent)
    await session.on_audio(tone(200))
    await asyncio.sleep(0.4)
    await session.on_audio(tone(100))
    await session.on_audio(tone(400))
    assert kinds(sent) == ["tts.hold", "tts.interrupt"]
    await session.close()


@pytest.mark.anyio
async def test_late_news_about_an_old_line_is_ignored():
    session, sent = await call(Brain(), Ears())
    await speaking(session, sent)
    await session.on_tts_state(False, session._say_id - 1)
    assert session.state == protocol.SPEAKING
    await session.close()


@pytest.mark.anyio
async def test_a_cough_before_a_line_sounds_only_delays_it():
    session, sent = await call(Brain(), Ears(""))
    await session.on_user_text("hello")
    await _until(lambda: said(sent))
    await session.on_audio(tone(200) + silence(300))
    await _until(lambda: "tts.resume" in kinds(sent))
    assert kinds(sent) == ["tts.hold", "tts.resume"]
    assert said(sent) == ["Sure thing."]
    assert [t.content for t in session.history.turns] == ["hello", "Sure thing."]
    await session.close()


@pytest.mark.anyio
async def test_they_dance_when_asked_and_know_it():
    brain = Seeing()
    session, sent = await call(brain, Ears())
    await session.on_user_text("can you dance for me")
    await _until(lambda: said(sent))
    assert [e["activity"] for e in sent if e["type"] == "scene.do"] == ["dance"]
    assert "dancing because" in brain.last[0]["content"]
    await session.close()


# ---------------------------------------------------------------------- seeing
@pytest.mark.anyio
async def test_the_newest_picture_goes_with_what_you_say():
    brain = Seeing()
    session, sent = await call(brain, Ears())
    assert sent[0]["vision_frames"] and sent[0]["vision_on_demand"]
    await session.on_vision_frame(JPEG)
    await session.on_user_text("what am I doing?")
    await _until(lambda: said(sent))
    assert brain.last[-1]["image"] == JPEG and brain.last[-1]["look"]
    await session.close()


@pytest.mark.anyio
async def test_an_old_picture_is_not_passed_off_as_now():
    brain = Seeing()
    session, sent = await call(brain, Ears())
    await session.on_vision_frame(JPEG)
    session._frame_at -= 60  # the camera went off a minute ago
    await session.on_user_text("what am I doing?")
    await _until(lambda: said(sent))
    assert "image" not in brain.last[-1]
    assert any(e["type"] == "vision.look" for e in sent)
    await session.close()


@pytest.mark.anyio
async def test_only_real_pictures_are_kept():
    session, _ = await call(Seeing(), Ears())
    for junk in ["", "%%%", base64.b64encode(b"not a jpeg").decode(), JPEG * 40000]:
        await session.on_vision_frame(junk)
    assert session._frame == ""
    await session.close()


def test_picture_reaches_only_models_that_can_look():
    turns = [ChatTurn(role="user", content="hi")]
    assert wire_messages(build_messages(turns, picture=JPEG))[-1]["content"] == "hi"
    messages = build_messages(turns, picture=JPEG, asked_to_look=True)
    assert UNSEEN in wire_messages(messages)[-1]["content"]
    assert wire_messages(messages, images=True)[-1]["content"][1]["type"] == "image_url"
    quiet = build_messages([ChatTurn(role="assistant", content="hi")], picture=JPEG, extra_instruction="x")
    assert quiet[-1]["role"] == "user" and quiet[-1]["image"] == JPEG


def test_noticing_needs_eyes():
    import random

    modes = {starter_instruction(1, random.Random(i))[0] for i in range(60)}
    seeing = {starter_instruction(1, random.Random(i), can_see=True)[0] for i in range(60)}
    assert "notice" not in modes and "notice" in seeing


def _router(answer):
    free = {"prompt": "0", "completion": "0"}
    catalogue = {"data": [
        {"id": "a/gemma-20b:free", "pricing": free, "architecture": {"input_modalities": ["text"]}},
        {"id": "b/llama-20b:free", "pricing": free, "architecture": {"input_modalities": ["text", "image"]}},
    ]}
    posts = []

    def handle(request):
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json=catalogue)
        body = json.loads(request.content)
        posts.append((body["model"], isinstance(body["messages"][-1]["content"], list)))
        assert body["provider"]["max_price"] == {"prompt": 0, "completion": 0}
        return answer(*posts[-1])

    client = httpx.AsyncClient(transport=httpx.MockTransport(handle), base_url="https://x/api/v1")
    return OpenRouterProvider("k", client=client), posts


def _reply(text):
    return httpx.Response(200, json={"choices": [{"message": {"content": text}}]})


@pytest.mark.anyio
async def test_pictures_go_to_a_free_model_with_eyes():
    router, posts = _router(lambda model, picture: _reply("You are reading."))
    message = {"role": "user", "content": "?", "image": JPEG, "look": True}
    assert await router.chat([message]) == "You are reading."
    assert posts == [("b/llama-20b:free", True)]


@pytest.mark.anyio
async def test_when_no_model_can_look_words_still_get_an_answer():
    router, posts = _router(
        lambda model, picture: httpx.Response(503) if picture else _reply("I can't make it out.")
    )
    message = {"role": "user", "content": "?", "image": JPEG}
    assert await router.chat([message]) == "I can't make it out."
    assert await router.chat([message])
    # The second time it does not waste a moment on the broken picture side.
    assert [picture for _, picture in posts] == [True, False, False]


@pytest.mark.anyio
async def test_auto_lets_whoever_can_see_look_and_never_pretends():
    from app.providers.auto import AutoProvider

    class Eyes(Brain):
        can_see = True
        works = True

        async def look(self, messages):
            return "You are waving." if self.works else None

    words, eyes = Seeing(), Eyes()
    auto = AutoProvider([("openrouter", lambda: words), ("gemini", lambda: eyes)])
    message = {"role": "user", "content": "?", "image": JPEG, "look": True, "admit": True}
    assert auto.can_see and await auto.chat([message]) == "You are waving."
    eyes.works = False
    assert await auto.chat([message])
    assert UNSEEN in words.last[-1]["content"] and "image" not in words.last[-1]


@pytest.mark.anyio
async def test_gemini_gets_the_picture():
    from app.providers.gemini import GeminiProvider

    seen = []

    def handle(request):
        seen.append(json.loads(request.content)["contents"][-1]["parts"])
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "Hi"}]}}]})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handle), base_url="https://x")
    gemini = GeminiProvider("k", "m", client=client)
    assert await gemini.look([{"role": "user", "content": "?", "image": JPEG}]) == "Hi"
    assert seen[0][1]["inlineData"] == {"mimeType": "image/jpeg", "data": JPEG}
