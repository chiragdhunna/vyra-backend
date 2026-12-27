"""Talking like a person: sentence by sentence, following along, watching."""

import asyncio
import base64
import json
import threading
import time

import pytest

from app.config import Settings
from app.conversation import SessionHistory, build_messages
from app.local_ai import find_files, pick_device
from app.providers.base import LLMProvider, ProviderError
from app.realtime import protocol
from app.realtime.aloud import Sentences, delivery
from app.realtime.ears import is_hum
from app.realtime.eyes import Journal, Seen, parse_seen
from app.realtime.session import RealtimeSession, just_listening
from app.realtime.sight import SightEngine
from app.realtime.stt import SttEngine
from app.realtime.tts import FakeTts
from app.realtime.vad import SPEECH_END, SPEECH_PAUSE, SPEECH_START, VadStream
from tests.test_jarvis import _until, silence, tone

JPEG = base64.b64encode(b"\xff\xd8\xff\xe0 not really").decode()


@pytest.fixture
def anyio_backend():
    return "asyncio"


# ------------------------------------------------------------- sentences
def feed(text, size=3):
    writer, out = Sentences("Vyra"), []
    for i in range(0, len(text), size):
        out += writer.feed(text[i : i + size])
    return writer, out + writer.finish()


@pytest.mark.parametrize("size", [1, 3, 7, 500])
def test_sentences_come_out_whole(size):
    writer, out = feed(
        "[emotion: happy] No way, you did it! I knew you would. So what now?", size
    )
    assert out == ["No way, you did it!", "I knew you would. So what now?"] or out == [
        "No way, you did it!", "I knew you would.", "So what now?"
    ] or " ".join(out) == "No way, you did it! I knew you would. So what now?"
    assert out[0] == "No way, you did it!"
    assert writer.emotion == "happy"


def test_tags_are_never_spoken():
    writer, out = feed("[emotion: excited] [do: dance] Okay, watch this, here I go!", 4)
    assert out == ["Okay, watch this, here I go!"]
    assert (writer.emotion, writer.act) == ("excited", "dance")


@pytest.mark.parametrize(
    "raw,emotion",
    [("That is really sad to hear. [emotion: sad]", "sad"),
     ("That is really sad to hear. [sad]", "sad"),
     ("[sad] That is really sad to hear.", "sad"),
     ("[sad: caring] That is really sad to hear.", "caring"),
     ("[yep: excited] That is really sad to hear.", "excited"),
     ("<think>hmm. what now.</think>That is really sad to hear.", None),
     ("That is really sad to hear. [emotion: sa", None)],
)
def test_fumbled_tags(raw, emotion):
    writer, out = feed(raw, 5)
    assert out[0] == "That is really sad to hear."
    assert not any("[" in s and "]" in s for s in out)
    if emotion:
        assert writer.emotion == emotion


def test_short_forms_do_not_end_a_sentence():
    _, out = feed("I had a very long chat with Dr. Smith about the stars.")
    assert out == ["I had a very long chat with Dr. Smith about the stars."]


def test_mood_colours_the_voice():
    assert delivery("+6%", "+0Hz", "sad") == ("-5%", "-5Hz")
    assert delivery("-8%", "-6Hz", None) == ("-8%", "-6Hz")


# --------------------------------------------------------------- listening
@pytest.mark.parametrize("text", ["Mm-hmm.", "Yeah.", "yeah, yeah", "Haha!", "Oh wow.", "Right, okay."])
def test_nodding_along(text):
    assert just_listening(text)


@pytest.mark.parametrize("text", ["Wait.", "Stop.", "Yeah, but why?", "No.", "Okay so I was thinking", ""])
def test_not_nodding_along(text):
    assert not just_listening(text)


def test_a_hum_is_known_by_its_sound():
    pytest.importorskip("numpy")  # comes with the speech recogniser
    import math
    import struct

    def sound(*parts):
        n = 16000 * 6 // 10
        return struct.pack(f"<{n}h", *(
            int(sum(a * math.sin(2 * math.pi * hz * i / 16000) for hz, a in parts))
            for i in range(n)
        ))

    assert is_hum(sound((180, 6000), (360, 1500)), 16000)
    assert not is_hum(sound((180, 6000), (900, 3000), (2300, 1000)), 16000)
    assert not is_hum(b"", 16000) and not is_hum(bytes(6400), 16000)


def test_early_heads_up_then_the_end():
    vad = VadStream(frame_ms=20, start_ms=40, end_silence_ms=400, early_ms=200,
                    detector=lambda f: float(any(f)))
    kinds = [k for k, _ in vad.feed(tone(300) + silence(260) + tone(200) + silence(500))]
    assert kinds == [SPEECH_START, SPEECH_PAUSE, SPEECH_PAUSE, SPEECH_END]


# ------------------------------------------------------------------ call
class Talker(LLMProvider):
    name = model = "talker"

    def __init__(self, *replies, gap=0.0):
        self.replies, self.gap, self.asked = list(replies), gap, []

    async def chat(self, messages):
        return "".join([d async for d in self.chat_stream(messages)])

    async def chat_stream(self, messages):
        self.asked.append(messages)
        reply = self.replies.pop(0) if self.replies else "[emotion: happy] Sure thing, my friend."
        if isinstance(reply, Exception):
            raise reply
        for word in reply.split(" "):
            await asyncio.sleep(self.gap)
            yield word + " "


class Ears(SttEngine):
    def __init__(self, *lines):
        self.lines, self.calls = list(lines), 0

    async def transcribe(self, pcm, rate):
        self.calls += 1
        return self.lines.pop(0) if self.lines else ""


class Timed(FakeTts):
    """Each word takes 100 ms, like a 48 kbit/s file of that length."""

    async def synthesize(self, text, words=None, emotion=None):
        self.spoken.append((text, emotion))
        at = 0
        for i, word in enumerate(text.split()):
            words.append([i * 100, text.find(word, at)])
            at = text.find(word, at) + len(word)
        return b"x" * (600 * len(words))


class Eyes(SightEngine):
    name, watches = "eyes", True

    def __init__(self, *seen, answer="They hold up two fingers."):
        self.seen, self.reply, self.asked = list(seen), answer, []

    async def watch(self, jpeg):
        return self.seen.pop(0) if self.seen else None

    async def answer(self, jpeg, question):
        self.asked.append(question)
        return self.reply


async def call(brain, ears=None, sight=None, tts=None, **settings):
    sent = []

    async def send(event):
        sent.append(event)

    options = dict(
        _env_file=None, local_ai=False, vad_engine="energy", vad_end_silence_ms=100,
        vad_min_utterance_ms=40, vad_start_ms=40, vad_pre_roll_ms=40, barge_grace_ms=0,
        barge_min_ms=60, echo_tail_seconds=0, greet_on_connect=False,
    )
    options.update(settings)
    session = RealtimeSession(
        send=send, settings=Settings(**options), provider=brain, stt=ears or Ears(),
        tts=tts or Timed(), sight=sight, can_hold=True, can_stream=True,
    )
    await session.start()
    return session, sent


def of(sent, kind):
    return [e for e in sent if e["type"] == kind]


LONG = (
    "[emotion: thinking] So I was walking home last night. Then this enormous cat "
    "stepped out in front of me. It looked right at me and just sat down."
)


@pytest.mark.anyio
async def test_the_first_sentence_does_not_wait_for_the_rest():
    voice = Timed()
    session, sent = await call(Talker(LONG, gap=0.03), tts=voice)
    began = time.monotonic()
    await session.on_user_text("tell me something")
    await _until(lambda: of(sent, "assistant.audio"))
    first = time.monotonic() - began
    await _until(lambda: of(sent, "assistant.end"))
    assert first < (time.monotonic() - began) * 0.7
    audio = of(sent, "assistant.audio")
    assert [a["part"] for a in audio] == [0, 1, 2]
    whole = of(sent, "assistant.more")[-1]["text"]
    assert [whole[a["at"]:].startswith(a["text"]) for a in audio] == [True] * 3
    assert len({a["id"] for a in audio}) == 1
    assert session.history.turns[-1].content == whole
    assert voice.spoken[0][1] == "thinking"
    # Word times keep counting through the whole line.
    times = [w[0] for w in session._words]
    assert times == sorted(times) and len(times) == len(whole.split())
    await session.close()


async def talking(session, sent, wait_for="assistant.end"):
    await session.on_user_text("tell me something")
    await _until(lambda: of(sent, wait_for))
    await session.on_tts_state(True, session._say_id)


@pytest.mark.anyio
async def test_mm_hm_does_not_stop_a_story():
    session, sent = await call(Talker(LONG), Ears("Mm-hmm."))
    await talking(session, sent)
    await session.on_audio(tone(200) + silence(600))
    await _until(lambda: of(sent, "tts.resume"))
    assert not of(sent, "tts.interrupt") and not of(sent, "user.final")
    assert session.state == protocol.SPEAKING
    await session.close()


@pytest.mark.anyio
async def test_a_long_yeah_makes_them_pick_the_story_up_again():
    session, sent = await call(Talker(LONG), Ears("Yeah, yeah."))
    await talking(session, sent)
    session._playing_since -= 0.7
    await session._barge_in()  # it went on long enough to stop them
    await session.on_audio(tone(200) + silence(600))
    await _until(lambda: len(of(sent, "assistant.say")) == 2)
    rest = of(sent, "assistant.say")[1]["text"]
    assert rest.endswith("just sat down.") and not rest.startswith("So I was")
    turns = session.history.turns
    assert [t.role for t in turns] == ["user", "assistant"]  # one turn, not two
    assert turns[-1].content.startswith("So I was") and "..." not in turns[-1].content
    await session.close()


@pytest.mark.anyio
async def test_they_know_what_you_cut_off():
    brain = Talker(LONG)
    session, sent = await call(brain, Ears("What colour was it?"))
    await talking(session, sent)
    session._playing_since -= 0.7
    await session.on_audio(tone(200) + silence(600))
    await _until(lambda: len(brain.asked) == 2)
    system = brain.asked[1][0]["content"]
    assert "They cut in just after you said" in system
    assert "just sat down" in system
    assert brain.asked[1][-1]["content"] == "What colour was it?"
    await _until(lambda: len(of(sent, "assistant.end")) == 2)
    await session.on_tts_state(False, session._say_id)
    await session.on_user_text("ok")
    await _until(lambda: len(brain.asked) == 3)
    assert "They cut in" not in brain.asked[2][0]["content"]  # only once
    await session.close()


@pytest.mark.anyio
async def test_cutting_in_stops_the_writing_too():
    session, sent = await call(Talker(LONG * 3, gap=0.02))
    await talking(session, sent, wait_for="assistant.audio")
    await session._barge_in()
    before = len(of(sent, "assistant.audio"))
    await asyncio.sleep(0.4)
    assert len(of(sent, "assistant.audio")) == before
    assert session.state == protocol.LISTENING
    await session.close()


@pytest.mark.anyio
async def test_a_long_reply_does_not_crowd_the_voice_service():
    class Counting(Timed):
        now = most = 0

        async def synthesize(self, text, words=None, emotion=None):
            self.now += 1
            self.most = max(self.most, self.now)
            await asyncio.sleep(0.02)
            self.now -= 1
            return await super().synthesize(text, words, emotion)

    voice = Counting()
    session, sent = await call(Talker(LONG * 3), tts=voice)
    await session.on_user_text("go on")
    await _until(lambda: of(sent, "assistant.end"))
    assert len(of(sent, "assistant.audio")) == 9 and voice.most == 2
    assert [a["part"] for a in of(sent, "assistant.audio")] == list(range(9))
    await session.close()


@pytest.mark.anyio
async def test_a_failed_reply_still_says_something():
    session, sent = await call(Talker(ProviderError("down")))
    await session.on_user_text("hello")
    await _until(lambda: of(sent, "assistant.end"))
    assert "brain" in of(sent, "assistant.say")[0]["text"]
    await session.close()


@pytest.mark.anyio
async def test_a_voice_that_fails_midway_hands_over_the_rest():
    class Hoarse(Timed):
        async def synthesize(self, text, words=None, emotion=None):
            if self.spoken:
                return None
            return await super().synthesize(text, words, emotion)

    session, sent = await call(Talker(LONG), tts=Hoarse())
    await session.on_user_text("hello")
    await _until(lambda: of(sent, "assistant.end"))
    audio = of(sent, "assistant.audio")
    assert len(audio) == 2 and audio[1]["audio_b64"] == ""
    assert audio[1]["text"].startswith("Then this") and audio[1]["text"].endswith("sat down.")
    await session.close()


@pytest.mark.anyio
async def test_words_worked_out_early_are_used_once():
    ears = Ears("I am home now")
    session, sent = await call(Talker(), ears, vad_early_ms=60)
    session._vad._detector = lambda f: float(any(f))
    for chunk in (tone(300), silence(70), silence(100)):
        await session.on_audio(chunk)
        await asyncio.sleep(0.02)
    await _until(lambda: of(sent, "user.final"))
    assert ears.calls == 1
    await session.close()


@pytest.mark.anyio
async def test_words_after_a_pause_are_not_lost():
    ears = Ears("I am", "I am home now")
    session, sent = await call(Talker(), ears, vad_early_ms=60)
    session._vad._detector = lambda f: float(any(f))
    session._stt = ears
    await session.on_audio(tone(300) + silence(70))
    await asyncio.sleep(0.02)
    await session.on_audio(tone(300) + silence(200))
    await _until(lambda: of(sent, "user.final"))
    assert of(sent, "user.final")[0]["text"] == "I am home now"
    await session.close()


def _edge(monkeypatch, *runs):
    """An Edge voice whose connections behave as told: (delay, result)."""
    from app.realtime import tts

    monkeypatch.setattr(tts, "_STALL_SECONDS", 0.05)
    voice, left = tts.EdgeTts("v", "+0%", "+0Hz", 2), list(runs)

    async def run(text, words, emotion, sound):
        delay, result = left.pop(0)
        if delay == "talking":  # slow, but we can hear it coming
            sound.set()
            delay = 0.2
        await asyncio.sleep(delay)
        if isinstance(result, Exception):
            raise result
        words.append([0, 0])
        return result

    voice._run = run
    return voice, left


@pytest.mark.anyio
@pytest.mark.parametrize("runs,expected,unused", [
    ([(0, b"one"), (0, b"two")], b"one", 1),            # quick: one is enough
    ([(1, b"one"), (0, b"two")], b"two", 0),            # stalled: overtaken
    ([(0, OSError()), (0, b"two")], b"two", 0),         # dropped: tried again
    ([(0.1, OSError()), (0.2, b"two")], b"two", 0),
    ([(1, b"one"), (1, b"two"), (0, b"3")], b"3", 0),   # twice unlucky
    ([("talking", b"one"), (0, b"two")], b"one", 1),    # long, not stalled
    ([(0, OSError())] * 3, None, 0),                    # the phone takes over
])
async def test_a_stalled_voice_is_overtaken(monkeypatch, runs, expected, unused):
    voice, left = _edge(monkeypatch, *runs)
    words = []
    assert await voice.synthesize("hi", words) == expected
    assert len(left) == unused
    assert words == ([[0, 0]] if expected else [])


@pytest.mark.anyio
@pytest.mark.parametrize("dropped", [0, 1])
async def test_a_silent_voice_service_is_given_up_on(monkeypatch, dropped):
    from app.realtime import tts

    monkeypatch.setattr(tts, "_LAST_WAIT", 0.1)
    runs = [(0, OSError())] * dropped + [(9, b"late")] * (3 - dropped)
    voice, _ = _edge(monkeypatch, *runs)
    began = time.monotonic()
    assert await voice.synthesize("hi", []) is None
    assert time.monotonic() - began < 1


# ------------------------------------------------- a reply is always heard
class SlowVoice(Timed):
    async def synthesize(self, text, words=None, emotion=None):
        await asyncio.sleep(0.2)
        return await super().synthesize(text, words, emotion)


@pytest.fixture
def impatient(monkeypatch):
    from app.realtime import session

    monkeypatch.setattr(session, "_PATIENCE", 0.5)


@pytest.mark.anyio
@pytest.mark.parametrize("gap", [0.1, 0.2, 0.3])
async def test_someone_who_keeps_talking_still_gets_an_answer(impatient, gap):
    """A real call: 24 things heard, 2 replies finished."""
    session, sent = await call(Talker(gap=0.02), tts=SlowVoice())
    for i in range(12):
        await session._on_speech_start()
        await asyncio.sleep(0.05)
        await session._handle_user_final(f"and here is thing number {i}")
        await asyncio.sleep(gap)
        if of(sent, "assistant.audio"):
            break
    assert of(sent, "assistant.audio") and i <= 8
    await session.close()


@pytest.mark.anyio
async def test_what_came_meanwhile_is_answered_next(impatient):
    brain = Talker("[happy] Hey, there you are.", "[happy] It is nearly six.")
    session, sent = await call(brain, tts=SlowVoice())
    await session.on_user_text("hello")
    session._owed_since -= 1
    await session._handle_user_final("hello?")  # any reply answers this
    await session.on_user_text("what time is it")
    await _until(lambda: of(sent, "assistant.end"))
    assert len(brain.asked) == 1 and not of(sent, "tts.interrupt")
    await session.on_tts_state(True, session._say_id)
    await session.on_tts_state(False, session._say_id)
    await _until(lambda: len(of(sent, "assistant.end")) == 2)
    assert [(t.role, t.content) for t in session.history.turns] == [
        ("user", "hello"), ("assistant", "Hey, there you are."),
        ("user", "what time is it"), ("assistant", "It is nearly six."),
    ]
    await session.close()


@pytest.mark.anyio
async def test_words_understood_late_are_not_an_interruption():
    class SlowEars(Ears):
        async def transcribe(self, pcm, rate):
            await asyncio.sleep(0.3)
            return await super().transcribe(pcm, rate)

    session, sent = await call(Talker(), SlowEars("Tell me about the desert."), vad_early_ms=0)
    await session.on_user_text("hello")
    await _until(lambda: of(sent, "assistant.end"))
    await session.on_audio(tone(200) + silence(300))
    await asyncio.sleep(0.05)
    await session.on_tts_state(True, session._say_id)
    await _until(lambda: of(sent, "user.final"))
    await asyncio.sleep(0.05)
    assert not of(sent, "tts.interrupt") and session.state == protocol.SPEAKING
    await session.on_tts_state(False, session._say_id)
    await _until(lambda: len(of(sent, "assistant.end")) == 2)
    assert session.history.turns[-2].content == "Tell me about the desert."
    await session.close()


class Recorded(SlowVoice):
    """Openers are at hand; anything else takes a while."""

    def has(self, text, emotion=None):
        from app.realtime.openers import everything

        return (text, emotion) in everything()

    async def synthesize(self, text, words=None, emotion=None):
        if self.has(text, emotion):
            return await Timed.synthesize(self, text, words, emotion)
        return await super().synthesize(text, words, emotion)


@pytest.mark.anyio
async def test_they_start_at_once_and_carry_on_from_there():
    brain = Talker("[emotion: caring] Oh no, come and sit down.", gap=0.03)
    session, sent = await call(brain, tts=Recorded())
    began = time.monotonic()
    await session._handle_user_final("I am very tired.")
    await _until(lambda: of(sent, "assistant.audio"))
    assert time.monotonic() - began < 0.15
    opener = of(sent, "assistant.audio")[0]["text"]
    await _until(lambda: of(sent, "assistant.end"))
    audio = of(sent, "assistant.audio")
    whole = of(sent, "assistant.more")[-1]["text"]
    assert [a["part"] for a in audio] == [0, 1] and len(of(sent, "assistant.say")) == 1
    assert whole == f"{opener} {audio[1]['text']}" == session.history.turns[-1].content
    assert whole.lower().count("oh no") <= 1
    assert f'out loud with "{opener}"' in brain.asked[0][0]["content"]
    await session.close()


@pytest.mark.anyio
async def test_talking_on_after_the_opener_is_one_thought():
    brain = Talker(gap=0.1)
    session, sent = await call(brain, tts=Recorded())
    await session._handle_user_final("I went to the market.")
    await _until(lambda: of(sent, "assistant.audio"))
    await session.on_tts_state(True, session._say_id)
    await session._handle_user_final("And then it rained.")
    await _until(lambda: of(sent, "assistant.end"))
    assert brain.asked[-1][-1]["content"] == "I went to the market. And then it rained."
    assert [t.role for t in session.history.turns] == ["user", "assistant"]
    # One "Mm, okay." is enough.
    assert sum(a["part"] == 0 for a in of(sent, "assistant.audio")) == 2
    assert of(sent, "assistant.say")[1]["text"] == "Sure thing, my friend."
    await session.close()


@pytest.mark.anyio
async def test_noise_after_the_opener_does_not_cost_the_answer(impatient):
    session, sent = await call(Talker(gap=0.05), tts=Recorded())
    await session._handle_user_final("Tell me about the desert.")
    await _until(lambda: of(sent, "assistant.audio"))
    await session.on_tts_state(True, session._say_id)
    session._owed_since -= 1
    await session._handle_user_final("something on the television")
    await _until(lambda: of(sent, "assistant.end"))
    assert not of(sent, "tts.interrupt")
    await session.close()


@pytest.mark.anyio
async def test_a_failure_after_the_opener_is_owned_up_to():
    session, sent = await call(Talker(ProviderError("down")), tts=Recorded())
    await session._handle_user_final("Tell me about the desert.")
    await _until(lambda: of(sent, "assistant.end"))
    assert "brain" in of(sent, "assistant.more")[-1]["text"]
    await session.close()


@pytest.mark.anyio
async def test_a_whole_sentence_needs_no_long_pause():
    async def ended(words):
        session, sent = await call(
            Talker(), Ears(words, words), vad_quick_end_ms=300
        )
        session._vad = VadStream(frame_ms=20, start_ms=40, end_silence_ms=900, early_ms=100,
                                 detector=lambda f: float(any(f)))
        await session.on_audio(tone(300))
        for _ in range(10):  # half a second of quiet
            await session.on_audio(silence(50))
            await asyncio.sleep(0.01)
        done = bool(of(sent, "user.final"))
        await session.close()
        return done

    assert await ended("I had lunch.")
    assert not await ended("I had lunch and")


@pytest.mark.anyio
async def test_both_starting_at_once_lets_them_go_first():
    session, sent = await call(Talker())
    await session.on_user_text("hello")
    await _until(lambda: of(sent, "assistant.end"))
    session._can_hold = False
    await session.on_audio(tone(200))  # already talking...
    session._can_hold = True
    session.state = protocol.SPEAKING
    session._speech_began -= 1
    await session.on_tts_state(True, session._say_id)
    assert of(sent, "tts.hold") and session._vad.in_speech
    await session.close()


def test_clips_are_kept(tmp_path):
    from app.realtime.tts import Clips

    clips = Clips(tmp_path / "voices")
    assert clips.get("k") is None
    clips.put("k", b"mp3", [[0, 0]])
    assert Clips(tmp_path / "voices").get("k") == (b"mp3", [[0, 0]])


@pytest.mark.anyio
async def test_asked_to_look_with_no_camera_they_say_so():
    from app.realtime.openers import BLIND

    brain, eyes = Talker("Your shirt is great!"), Eyes()
    session, sent = await call(brain, sight=eyes)
    await session.on_user_text("What do you think about my shirt?")
    await _until(lambda: of(sent, "assistant.end"), 8)
    assert of(sent, "assistant.say")[-1]["text"] in BLIND
    assert not brain.asked and not eyes.asked
    await session.close()


@pytest.mark.parametrize("text,kind", [
    ("Can you hear me properly?", "here"), ("Hello, are you there?", "here"),
    ("Hi, hello.", "hello"), ("Wait, stop.", "stop"), ("I am very tired.", "heavy"),
    ("I passed my exam!", "good"), ("Tell me about the desert.", "question"),
    ("I had lunch.", "other"),
])
def test_opening_words_fit(text, kind):
    from app.realtime.openers import kind_of

    assert kind_of(text) == kind


@pytest.mark.parametrize("opener,sentence,left", [
    ("Oh no.", "Oh no, how are you feeling?", "How are you feeling?"),
    ("Hmm, let me think.", "Hmm, the desert is hot.", "The desert is hot."),
    ("Mm, okay.", "Lunch sounds good.", "Lunch sounds good."),
    ("Oh no.", "Oh no!", "Oh no!"),
])
def test_the_opening_is_not_said_twice(opener, sentence, left):
    from app.realtime.openers import without_repeat

    assert without_repeat(opener, sentence) == left


# ------------------------------------------------- voices made on this PC
class FakeSpeaker:
    def __init__(self, fail=False):
        from concurrent.futures import ThreadPoolExecutor

        self.worker, self.fail, self.said = ThreadPoolExecutor(1), fail, []

    def say(self, text, voice, speed, higher):
        time.sleep(0.02)
        self.said.append((text, voice, round(speed, 3), higher))
        if self.fail:
            raise RuntimeError("broken")
        return b"here", [[0, 0]]


@pytest.mark.anyio
async def test_the_voice_on_this_pc_speaks_with_mood(tmp_path):
    from app.characters import get_character
    from app.realtime.tts import Clips, LocalTts

    speaker, backup, words = FakeSpeaker(), FakeTts(), []
    voice = LocalTts(speaker, get_character("vyra"), backup, Clips(tmp_path))
    assert await voice.synthesize("Oh no.", words, "sad") == b"here"
    assert speaker.said == [("Oh no.", "F4", round(1.06 * 0.89, 3), -5)]
    assert words == [[0, 0]] and not backup.spoken
    await voice.stock([("Hey!", "happy")])
    assert voice.has("Hey!", "happy") and not voice.has("Hey!", "sad")
    count = len(speaker.said)
    assert await voice.synthesize("Hey!", [], "happy") == b"here" and len(speaker.said) == count


@pytest.mark.anyio
async def test_the_online_voice_stands_in_but_is_never_recorded(tmp_path):
    from app.characters import get_character
    from app.realtime.tts import Clips, LocalTts

    backup = FakeTts()
    voice = LocalTts(FakeSpeaker(fail=True), get_character("kaito"), backup, Clips(tmp_path))
    assert (await voice.synthesize("Hello.", [])).startswith(b"ID3FAKE")
    await voice.stock([("Hey!", "happy")])
    assert not voice.has("Hey!", "happy") and backup.spoken == ["Hello."]


@pytest.mark.anyio
async def test_a_dropped_reply_leaves_nothing_in_the_queue():
    from app.characters import get_character
    from app.realtime.tts import LocalTts

    speaker, busy, go_on = FakeSpeaker(), threading.Event(), threading.Event()
    say = speaker.say

    def slowly(*args):
        busy.set()
        go_on.wait(5)
        return say(*args)

    speaker.say = slowly
    voice = LocalTts(speaker, get_character("sora"))
    jobs = [asyncio.ensure_future(voice.synthesize(f"Line {i}.")) for i in range(5)]
    await _until(busy.is_set)  # the first is being made, four are waiting
    for job in jobs:
        job.cancel()
    await asyncio.gather(*jobs, return_exceptions=True)
    go_on.set()
    await asyncio.get_running_loop().run_in_executor(speaker.worker, lambda: None)
    assert [said[0] for said in speaker.said] == ["Line 0."]


def test_everyone_has_a_voice_of_their_own_here():
    from app.characters import CHARACTERS

    assert len({c.local_voice for c in CHARACTERS.values()}) == 5


def test_words_are_placed_by_ear():
    np = pytest.importorskip("numpy")
    from app.realtime.speaker import word_times

    def hum(seconds):
        return np.sin(np.arange(int(seconds * 44100)) * 0.03) * 0.3

    quiet = np.zeros(int(0.4 * 44100))
    text = "Wait, tell me what happened."
    times = word_times(text, np.concatenate([hum(0.4), quiet, hum(1.2)]))
    assert [text[at:].split()[0] for _, at in times] == text.split()
    starts = [ms for ms, _ in times]
    assert starts[0] < 30 and abs(starts[1] - 800) < 40  # right after the pause
    assert starts == sorted(starts) and starts[-1] < 2000
    assert word_times("...", hum(1)) == [] and word_times("Hi", np.zeros(0)) == []


def test_length_is_read_from_the_sound_file():
    from app.realtime.aloud import mp3_ms

    assert mp3_ms(b"x" * 600) == 100  # unknown: as the online voices
    assert mp3_ms(bytes([0xFF, 0xF3, 0x64, 0xC0]) + bytes(596)) == 100  # 48 kbit/s
    assert mp3_ms(bytes([0xFF, 0xFB, 0x70, 0xC0]) + bytes(1196)) == 100  # 96 kbit/s


def test_sound_made_here_has_the_right_length():
    np = pytest.importorskip("numpy")
    pytest.importorskip("av")
    from app.realtime.aloud import mp3_ms
    from app.realtime.speaker import to_mp3

    sound = np.sin(np.arange(2 * 44100) * 0.03).astype("float32") * 0.3
    assert abs(mp3_ms(to_mp3(sound)) - 2000) < 80


@pytest.mark.parametrize("text,stuck", [
    ("Wait Stop Wait Stop Wait Stop", True), ("What What What What", True),
    ("Tell me about the desert.", False), ("I went there and then I went home", False),
])
def test_repeating_ears_are_noticed(text, stuck):
    from app.realtime.stt import _STUCK

    assert bool(_STUCK.search(text)) == stuck


@pytest.mark.anyio
async def test_a_line_is_never_left_paused():
    """The sound began just as they were asked to hold it."""
    session, sent = await call(Talker())
    await session.on_user_text("hello")
    await _until(lambda: of(sent, "assistant.end"))
    await session.on_audio(tone(200))
    assert of(sent, "tts.hold")
    await session.on_tts_state(True, session._say_id)  # forgets the half-heard noise
    session._held_at -= 2
    await session.on_audio(silence(100))
    assert of(sent, "tts.resume") and not of(sent, "tts.interrupt")
    await session.close()


@pytest.mark.anyio
async def test_wait_still_means_wait(impatient):
    brain = Talker()
    session, sent = await call(brain, tts=SlowVoice())
    await session.on_user_text("tell me about your day")
    session._owed_since -= 1
    await session._handle_user_final("No wait, tell me about Kaito.")
    await _until(lambda: of(sent, "assistant.end"))
    assert len(brain.asked) == 2 or "Kaito" in brain.asked[-1][-1]["content"]
    await session.close()


@pytest.mark.anyio
async def test_noticing_a_smile_never_replaces_an_answer():
    brain = Talker(gap=0.05)
    session, sent = await call(brain)
    await session.on_user_text("how are you")
    await asyncio.sleep(0.02)
    await session._say_instruction("They smiled.", proactive=True)
    await _until(lambda: of(sent, "assistant.end"))
    assert len(brain.asked) == 1 and "smiled" not in str(brain.asked)
    await session.close()


# ------------------------------------------------------------------ eyes
def seen(activity, doing="", mood="neutral", ago=0.0):
    return Seen(doing or activity, activity, mood, time.monotonic() - ago)


@pytest.mark.anyio
async def test_without_a_picture_they_are_told_not_to_make_one_up():
    brain = Talker()
    session, sent = await call(brain, sight=Eyes(seen("eating", "eating noodles")))
    await session.on_user_text("I just got home")
    await _until(lambda: len(brain.asked) == 1)
    assert "You have no picture" in brain.asked[0][0]["content"]
    await session.on_vision_frame(JPEG)
    await _until(lambda: session._journal.fresh())
    await _until(lambda: of(sent, "assistant.end"))
    await session.on_tts_state(True, session._say_id)
    await session.on_tts_state(False, session._say_id)
    await session.on_user_text("so how was your day")
    await _until(lambda: len(brain.asked) == 2)
    assert "You have no picture" not in brain.asked[1][0]["content"]
    await session.close()


def test_journal_waits_for_a_second_look():
    journal = Journal()
    assert journal.add(seen("using a computer")) is None
    assert journal.add(seen("eating")) is None  # perhaps a mistake
    assert journal.add(seen("using a computer")) is None
    assert journal.add(seen("eating")) is None
    news = journal.add(seen("eating", "eating noodles from a bowl"))
    assert "eating noodles" in news and "using a computer" in news
    note = journal.note()
    assert "eating noodles" in note and "Earlier" in note and "using a computer" in note


def test_journal_notices_a_lasting_mood_once():
    journal = Journal()
    journal.add(seen("just facing you"))
    assert journal.add(seen("just facing you", mood="sad")) is None
    assert "sad" in journal.add(seen("just facing you", mood="sad"))
    assert journal.add(seen("just facing you", mood="sad")) is None


def test_journal_never_claims_old_news():
    journal = Journal()
    journal.add(seen("eating", ago=60))
    assert journal.note() is None
    journal.add(seen("away from the camera"))
    assert "can't see them" in journal.note()


def test_parse_seen_survives_nonsense():
    for raw in ("oops", "[]", '{"face": "x"}', '{"sight": " . "}', "null"):
        assert parse_seen(raw) is None


@pytest.mark.parametrize("sight,activity", [
    ("A person in a red jacket is skiing on a snowy slope.", "exercising"),
    ("The woman is holding a pink phone and looking at it.", "using a phone"),
    ("A man sits at a desk typing on a laptop.", "using a computer"),
    ("A young woman is eating noodles while looking at her phone.", "eating"),
    ("A man is drinking from a mug in a kitchen.", "drinking"),
    ("A person is sitting on a sofa, not holding a phone.", "just facing you"),
    ("A woman is looking at the camera with nothing in her hands.", "just facing you"),
    ("The man is holding a red toy up to the camera.", "showing you something"),
    ("Nobody is there, only an empty chair.", "away from the camera"),
    ("No person is visible in the room.", "away from the camera"),
    ("The person is lying in bed under a blanket.", "lying down"),
])
def test_sorting_what_was_seen(sight, activity):
    assert parse_seen(json.dumps({"sight": sight, "face": ""})).activity == activity


@pytest.mark.parametrize("face,mood", [
    ("Smiling warmly.", "happy"), ("Focused and slightly concerned", "worried"),
    ("neutral", "neutral"), ("calm, not smiling", "neutral"), ("yawning", "tired"),
    ("She has a slight frown", "sad"),
])
def test_sorting_faces(face, mood):
    assert parse_seen(json.dumps({"sight": "A man sits.", "face": face})).mood == mood


def test_the_brain_is_not_told_who_they_seem_to_be():
    seen = parse_seen(json.dumps({"sight": "A young woman with dark hair is reading.", "face": ""}))
    assert seen.doing == "Your friend with dark hair is reading"


@pytest.mark.anyio
async def test_what_they_see_reaches_the_brain_in_words_only():
    brain = Talker()
    eyes = Eyes(seen("eating", "eating a green apple"))
    session, sent = await call(brain, sight=eyes)
    await session.on_vision_frame(JPEG)
    await asyncio.sleep(0.02)
    await session.on_user_text("I am so tired today")
    await _until(lambda: brain.asked)
    assert "eating a green apple" in brain.asked[0][0]["content"]
    assert not any(m.get("image") for m in brain.asked[0])
    assert eyes.asked == []
    await session.close()


@pytest.mark.anyio
async def test_asking_makes_them_look_properly():
    brain, eyes = Talker(), Eyes()
    session, sent = await call(brain, sight=eyes)
    await session.on_vision_frame(JPEG)
    await session.on_user_text("How many fingers am I holding up?")
    await _until(lambda: brain.asked)
    assert "two fingers" in brain.asked[0][0]["content"]
    await session.close()


@pytest.mark.anyio
async def test_a_slow_look_is_talked_over():
    class Slow(Eyes):
        async def answer(self, jpeg, question):
            await asyncio.sleep(1.7)
            return self.reply

    brain = Talker()
    session, sent = await call(brain, sight=Slow())
    await session.on_vision_frame(JPEG)
    await session.on_user_text("How many fingers am I holding up?")
    await _until(lambda: of(sent, "assistant.say"))
    assert "l" in of(sent, "assistant.say")[0]["text"] and not brain.asked
    await session.on_tts_state(True, session._say_id)
    await asyncio.sleep(0.6)
    assert not brain.asked, "must finish that sentence first"
    await session.on_tts_state(False, session._say_id)
    await _until(lambda: brain.asked)
    assert "two fingers" in brain.asked[0][0]["content"]
    assert [m["role"] for m in brain.asked[0]] == ["system", "user"]
    await session.close()


@pytest.mark.anyio
async def test_silence_is_better_than_saying_it_again():
    brain = Talker("[emotion: caring] Long days are the worst, honestly. And you?",
                   "[emotion: caring] Long days are the worst, honestly.")
    session, sent = await call(brain, proactive_idle_seconds=0.2, proactive_max_nudges=1)
    await session.on_user_text("I had a long day")
    await _until(lambda: of(sent, "assistant.end"))
    await session.on_tts_state(True, session._say_id)
    await session.on_tts_state(False, session._say_id)
    await _until(lambda: len(brain.asked) == 2)
    assert "not something they said" in brain.asked[1][-1]["content"]
    await asyncio.sleep(0.2)
    assert len(of(sent, "assistant.say")) == 1
    assert session.state == protocol.LISTENING
    await session.close()


@pytest.mark.anyio
async def test_a_picture_nobody_could_read_is_admitted():
    brain = Talker()
    session, sent = await call(brain, sight=Eyes(answer=None))
    await session.on_vision_frame(JPEG)
    await session.on_user_text("What am I doing?")
    await _until(lambda: brain.asked)
    assert "can't make them out" in brain.asked[0][0]["content"]
    await session.close()


@pytest.mark.anyio
async def test_they_remark_on_a_change_when_it_is_quiet():
    brain = Talker()
    eyes = Eyes(seen("reading"), seen("dancing"), seen("dancing", "dancing around the room"))
    session, sent = await call(
        brain, sight=eyes, notice_cooldown_seconds=0, proactive_idle_seconds=600
    )
    for _ in range(3):
        await session.on_vision_frame(JPEG)
        await asyncio.sleep(0.05)
    session._last_activity -= 5
    await _until(lambda: brain.asked)
    assert "dancing around the room" in brain.asked[0][-1]["content"]
    await session.close()


@pytest.mark.anyio
@pytest.mark.parametrize("activity,speaks", [("asleep", False), ("reading", True)])
async def test_they_do_not_wake_you_to_chat(activity, speaks):
    brain = Talker()
    session, sent = await call(
        brain, sight=Eyes(seen(activity)), proactive_idle_seconds=0.1
    )
    await session.on_vision_frame(JPEG)
    await asyncio.sleep(0.8)
    assert bool(brain.asked) == speaks
    await session.close()


@pytest.mark.anyio
async def test_a_reply_that_is_only_an_action_still_gets_words():
    session, sent = await call(Talker("[emotion: excited] [do: stretch]"))
    await session.on_user_text("show me something")
    await _until(lambda: of(sent, "assistant.end"))
    assert of(sent, "scene.do")[0]["activity"] == "stretch"
    assert "say that again" not in of(sent, "assistant.say")[0]["text"]
    await session.close()


def test_wake_is_harmless_without_a_local_model(make_client):
    client = make_client()
    assert client.post("/wake").json() == {"local": False}


# ------------------------------------------------------------- small parts
def test_history_joins_a_line_that_was_picked_up_again():
    history = SessionHistory()
    history.add_user("hi")
    history.add_assistant("One two three")
    history.cut_short("One two")
    history.add_assistant("three")
    assert history.turns[-1].content == "One two three"


def test_seeing_replaces_the_vague_camera_sense():
    from app.schemas import VisionContext

    system = build_messages([], vision=VisionContext(present=True, smiling=True), seen="They are eating.")[0]
    assert "They are eating." in system["content"] and "Camera sense" not in system["content"]
    assert "They are eating." in system["compact"]


def test_the_real_graphics_card_is_chosen():
    listing = """Available devices:
  Vulkan0: Intel(R) UHD Graphics (8110 MiB, 7448 MiB free)
  Vulkan1: NVIDIA GeForce GTX 1650 (4149 MiB, 3558 MiB free)"""
    assert pick_device(listing) == "Vulkan1"
    assert pick_device("Available devices:\n  Vulkan0: Intel(R) UHD Graphics") is None


def test_half_installed_models_are_ignored(tmp_path):
    (tmp_path / "bin").mkdir()
    (tmp_path / "models").mkdir()
    assert find_files(tmp_path) is None
    (tmp_path / "bin" / "llama-server.exe").write_bytes(b"x")
    (tmp_path / "models" / "a.gguf").write_bytes(b"xx")
    assert find_files(tmp_path) is None
    (tmp_path / "models" / "a-mmproj.gguf").write_bytes(b"x")
    assert find_files(tmp_path)[1].name == "a.gguf"
    assert find_files(tmp_path, wanted="b") is None
