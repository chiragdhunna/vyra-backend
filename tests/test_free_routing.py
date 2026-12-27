"""Free-only model choice, failover order, characters and key setup."""

import asyncio
import json

import httpx
import pytest

from app.api import setup as setup_api
from app.characters import CHARACTERS
from app.conversation import build_messages
from app.providers.auto import AutoProvider
from app.providers.base import LLMProvider, ProviderError, wire_messages
from app.providers.ollama import OllamaProvider
from app.providers.openrouter import (
    DailyLimitReached,
    OpenRouterProvider,
    rank_free_models,
)
from app.schemas import ChatTurn


@pytest.fixture()
def anyio_backend():
    return "asyncio"


def _model(model_id, price="0", outputs=("text",)):
    return {
        "id": model_id,
        "pricing": {"prompt": price, "completion": price},
        "architecture": {"output_modalities": list(outputs)},
    }


CATALOGUE = [
    _model("big/paid-30b", "0.000001"),
    _model("x/toolcall:free"),
    _model("nvidia/nemotron-550b:free"),
    _model("google/gemma-26b-it:free"),
    _model("google/gemma-31b-it:free"),
    _model("openrouter/free"),
    {"id": "mystery/unpriced"},
]
MESSAGES = [{"role": "system", "content": "long", "compact": "short"}, {"role": "user", "content": "hey"}]


def test_only_free_chat_models_are_ranked_smallest_first():
    assert rank_free_models(CATALOGUE) == [
        "google/gemma-26b-it:free",
        "google/gemma-31b-it:free",
        "nvidia/nemotron-550b:free",
    ]


def _provider(reply, **kwargs):
    seen = []

    def handler(request):
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": CATALOGUE})
        body = json.loads(request.content)
        seen.append(body)
        return reply(body)

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="https://or.test/api/v1"
    )
    return OpenRouterProvider(api_key="k", client=client, **kwargs), seen


def _ok(text):
    return httpx.Response(200, json={"choices": [{"message": {"content": text}}]})


@pytest.mark.anyio
async def test_fails_over_and_never_allows_a_paid_price():
    provider, seen = _provider(
        lambda b: httpx.Response(429, text="slow down") if "26b" in b["model"] else _ok("hi")
    )
    assert await provider.chat(MESSAGES) == "hi"
    assert [b["model"] for b in seen] == [
        "google/gemma-26b-it:free",
        "google/gemma-31b-it:free",
    ]
    assert all(b["provider"]["max_price"] == {"prompt": 0, "completion": 0} for b in seen)
    assert all("compact" not in m for b in seen for m in b["messages"])
    await provider.chat(MESSAGES)  # the limited model is rested, not retried
    assert seen[-1]["model"] == "google/gemma-31b-it:free" and len(seen) == 3


@pytest.mark.anyio
async def test_paid_pin_is_ignored_and_daily_limit_stops_retries():
    provider, seen = _provider(
        lambda b: httpx.Response(429, text="free-models-per-day"), model="big/paid-30b"
    )
    with pytest.raises(DailyLimitReached):
        await provider.chat(MESSAGES)
    assert len(seen) == 1 and seen[0]["model"].endswith(":free")


class _Stub(LLMProvider):
    def __init__(self, reply=None):
        self.model, self.reply, self.calls = "m", reply, 0

    async def chat(self, messages):
        self.calls += 1
        if self.reply is None:
            raise ProviderError("down")
        return self.reply

    async def chat_stream(self, messages):
        yield await self.chat(messages)


@pytest.mark.anyio
async def test_auto_falls_through_and_rests_the_broken_provider():
    broken, good = _Stub(), _Stub("yo")

    def unavailable():
        raise ProviderError("no key")

    auto = AutoProvider([("a", unavailable), ("b", lambda: broken), ("c", lambda: good)])
    assert await auto.chat(MESSAGES) == "yo"
    assert await auto.chat(MESSAGES) == "yo"
    assert broken.calls == 1 and auto.model == "c: m"
    assert [d async for d in auto.chat_stream(MESSAGES)] == ["yo"]


@pytest.mark.anyio
async def test_auto_says_what_is_missing():
    def no_key():
        raise ProviderError("open /setup")

    auto = AutoProvider([("openrouter", no_key), ("ollama", lambda: _Stub())])
    with pytest.raises(ProviderError, match="open /setup.*down"):
        await auto.chat(MESSAGES)


def test_small_local_models_get_the_short_prompt():
    payload = OllamaProvider(host="http://x", model="m")._payload(MESSAGES, False)
    assert payload["messages"][0] == {"role": "system", "content": "short"}
    assert wire_messages(MESSAGES)[0]["content"] == "long"


def test_each_character_has_its_own_prompt_and_activity():
    assert len(CHARACTERS) == 5
    turns = [ChatTurn(role="user", content="hi")]
    prompts = set()
    for cid, character in CHARACTERS.items():
        system = build_messages(turns, character_id=cid, activity="cooking dinner")[0]
        assert f"You are {character.name}" in system["content"]
        assert "cooking dinner" in system["content"]
        assert len(system["compact"]) < len(system["content"]) / 4
        prompts.add(system["content"])
    assert len(prompts) == 5
    assert "You are Vyra" in build_messages(turns, character_id="nobody")[0]["content"]


def test_characters_endpoint_and_character_over_websocket(make_client):
    client = make_client()
    assert [c["id"] for c in client.get("/characters").json()] == list(CHARACTERS)
    with client.websocket_connect("/realtime") as ws:
        ws.send_json({"type": "session.start", "greet": False, "client_stt": True, "character": "taren"})
        assert ws.receive_json()["type"] == "session.ready"
        ws.send_json({"type": "scene.state", "activity": "training"})
        ws.send_json({"type": "user.text", "text": "hello"})
        while ws.receive_json()["type"] != "assistant.say":
            pass


def test_setup_is_refused_to_other_devices(make_client):
    assert make_client().get("/setup").status_code == 403


def test_save_env_value_keeps_other_lines(tmp_path):
    env = tmp_path / ".env"
    env.write_text("# note\nA=1\nKEY=old\n", encoding="utf-8")
    setup_api.save_env_value("KEY", "new", env)
    setup_api.save_env_value("B", "2", env)
    assert env.read_text(encoding="utf-8") == "# note\nA=1\nKEY=new\nB=2\n"


@pytest.mark.anyio
async def test_neural_voice_differs_per_character_and_times_words(monkeypatch):
    from app.config import Settings
    from app.realtime import tts

    made = []

    class Communicate:
        def __init__(self, text, **options):
            made.append(options["voice"])

        async def stream(self):
            yield {"type": "WordBoundary", "offset": 1_000_000, "text": "so"}
            yield {"type": "audio", "data": b"mp3"}
            yield {"type": "WordBoundary", "offset": 5_000_000, "text": "so"}

    monkeypatch.setattr(tts, "edge_tts", type("E", (), {"Communicate": Communicate}))
    monkeypatch.setattr(tts, "_EDGE_AVAILABLE", True)
    settings = Settings(
        tts_provider="edge", edge_tts_voice="", tts_open_lines=False, quick_openers=False,
        _env_file=None,
    )
    for character in CHARACTERS.values():
        words = []
        engine = tts.build_tts(settings, character)
        assert await engine.synthesize("so, so", words) == b"mp3"
        assert words == [[100, 0], [500, 4]]
    assert len(set(made)) == 5


# ---------------------------------------------------- the PC as a quick backup
class _Voice(LLMProvider):
    def __init__(self, name, delay, text="hello there", fail=False):
        self.name = self.model = name
        self.delay, self.text, self.fail, self.closed = delay, text, fail, False

    async def chat(self, messages):
        return self.text

    async def chat_stream(self, messages):
        try:
            await asyncio.sleep(self.delay)
            if self.fail:
                raise ProviderError("down")
            for word in self.text.split():
                yield word + " "
        finally:
            self.closed = True


def _speak(monkeypatch, online, local):
    from app.providers import auto

    monkeypatch.setattr(auto, "_PATIENCE", 0.05)
    brain = auto.AutoProvider([("openrouter", lambda: online), ("local", lambda: local)])

    async def run():
        return "".join([d async for d in brain.chat_stream([{"role": "user", "content": "x"}])])

    return asyncio.run(run()).strip(), brain


def test_a_quick_online_model_is_the_only_one_asked(monkeypatch):
    online, local = _Voice("o", 0, "from afar"), _Voice("local", 0, "from here")
    text, brain = _speak(monkeypatch, online, local)
    assert (text, brain.active, local.closed) == ("from afar", "openrouter", False)


def test_a_slow_online_model_is_overtaken(monkeypatch):
    online, local = _Voice("o", 5, "from afar"), _Voice("local", 0.05, "from here")
    text, brain = _speak(monkeypatch, online, local)
    assert (text, brain.active, online.closed) == ("from here", "local", True)


def test_online_may_still_win_after_the_backup_started(monkeypatch):
    text, brain = _speak(monkeypatch, _Voice("o", 0.12, "from afar"), _Voice("local", 5))
    assert (text, brain.active) == ("from afar", "openrouter")


def test_when_online_fails_the_backup_answers(monkeypatch):
    for delay in (0, 0.1):
        text, brain = _speak(monkeypatch, _Voice("o", delay, fail=True), _Voice("local", 0.2, "from here"))
        assert (text, brain.active) == ("from here", "local")


def test_both_failing_is_an_error(monkeypatch):
    with pytest.raises(ProviderError):
        _speak(monkeypatch, _Voice("o", 0.1, fail=True), _Voice("local", 0.1, fail=True))


def test_a_model_that_thinks_in_silence_is_passed_over(monkeypatch):
    from app.providers import openrouter

    monkeypatch.setattr(openrouter, "_FIRST_WORD_BUDGET", 0.1)

    class Slow(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b": hold on\n\n"
            await asyncio.sleep(5)

    def answer(request):
        if request.url.path.endswith("/models"):
            free = {"prompt": "0", "completion": "0"}
            return httpx.Response(200, json={"data": [
                {"id": "google/gemma-9b:free", "pricing": free},
                {"id": "meta/llama-8b:free", "pricing": free}]})
        if "gemma" in json.loads(request.content)["model"]:
            return httpx.Response(200, stream=Slow())
        chunk = json.dumps({"choices": [{"delta": {"content": "Hi there."}}]})
        return httpx.Response(200, text=f"data: {chunk}\n\ndata: [DONE]\n\n")

    client = httpx.AsyncClient(transport=httpx.MockTransport(answer), base_url="https://x/api/v1")
    provider = OpenRouterProvider(api_key="k", client=client)

    async def run():
        said = "".join([d async for d in provider.chat_stream([{"role": "user", "content": "x"}])])
        return said, await provider.candidates()

    said, next_time = asyncio.run(run())
    assert said == "Hi there."
    assert "google/gemma-9b:free" not in next_time
