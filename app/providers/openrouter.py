"""OpenRouter, restricted to models that cost nothing.

The model list is not hard-coded: free models appear and disappear weekly, so
we read OpenRouter's public catalogue, keep only entries whose every price is
zero, rank them for *spoken chat* (small and quick beats huge and slow), and
walk down the ranking when one is rate-limited or down.

``require_free`` is enforced twice: when picking models, and on every request
through ``provider.max_price = 0`` so OpenRouter itself refuses to bill.
"""

import asyncio
import json
import logging
import re
import time
from typing import AsyncIterator, Dict, List, Optional

import httpx

from .base import LLMProvider, Message, ProviderError, has_image, wire_messages

logger = logging.getLogger("vyra.openrouter")

BASE_URL = "https://openrouter.ai/api/v1"
FREE_ROUTER = "openrouter/free"
_CATALOGUE_TTL = 6 * 3600
_REPLY_BUDGET = 25.0  # seconds; past this another brain should have a go
# How long a look may take before answering without the picture. Longer when
# they asked about something only the picture can tell.
_GLANCE_BUDGET = 5.0
_LOOK_BUDGET = 9.0
# Some models accept a request and then think in silence for half a minute.
_FIRST_WORD_BUDGET = 5.0
_RETRY_WHEN_ASKED = 30.0  # ask again if its last failure was a while ago
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)

# Not conversation models, whatever their price.
_NOT_CHAT = re.compile(
    r"tool|coder|code|guard|safety|embed|rerank|moderation|ocr|lyria|math", re.I
)
# Families known to hold a persona and answer briefly, best first.
_PREFERRED = ("gemma", "llama", "mistral", "qwen", "glm", "nemotron", "gpt-oss")


class DailyLimitReached(ProviderError):
    """The account's free allowance is used up; no other model will help."""


def is_free(model: dict) -> bool:
    pricing = model.get("pricing") or {}
    if not pricing:
        return False
    try:
        return all(
            float(v or 0) == 0 for v in pricing.values() if not isinstance(v, (dict, list))
        )
    except (TypeError, ValueError):
        return False


def _size_in_billions(model_id: str) -> float:
    sizes = re.findall(r"(\d+(?:\.\d+)?)b\b", model_id.lower())
    return max((float(s) for s in sizes), default=120.0)


def rank_free_models(catalogue: List[dict]) -> List[str]:
    """Free text-chat models, quickest sensible choice first."""
    ranked = []
    for model in catalogue:
        model_id = model.get("id", "")
        outputs = (model.get("architecture") or {}).get("output_modalities") or ["text"]
        if (
            not is_free(model)
            or model_id == FREE_ROUTER
            or model_id.startswith("~")  # aliases of models already listed
            or outputs != ["text"]
            or _NOT_CHAT.search(model_id)
        ):
            continue
        family = next(
            (i for i, name in enumerate(_PREFERRED) if name in model_id), len(_PREFERRED)
        )
        size = _size_in_billions(model_id)
        # Under ~7B personas wobble; far above ~40B replies arrive too late.
        size_penalty = 3 if size < 7 else 0 if size <= 40 else 2
        ranked.append((family + size_penalty, size, model_id))
    ranked.sort()
    return [model_id for _, _, model_id in ranked]


class OpenRouterProvider(LLMProvider):
    name = "openrouter"
    can_see = True

    def __init__(
        self,
        api_key: str,
        model: str = "",
        temperature: float = 0.9,
        timeout: float = 12.0,
        max_tokens: int = 220,
        client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        if not api_key:
            raise ProviderError("No OpenRouter key yet - open /setup to connect one.")
        self._pinned = model.strip()
        self.model = self._pinned or "free (auto)"
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._models: List[str] = []
        self._sighted: set = set()  # models that accept pictures
        self._blind_until: Dict[str, float] = {}
        self._misses: Dict[str, int] = {}
        self._loaded_at = 0.0
        self._cooldown: Dict[str, float] = {}
        self._refusals: Dict[str, int] = {}
        self._client = client or httpx.AsyncClient(
            base_url=BASE_URL,
            timeout=timeout,
            headers={"Authorization": f"Bearer {api_key}", "X-Title": "Companion"},
        )

    async def candidates(self) -> List[str]:
        now = time.monotonic()
        if not self._models or now - self._loaded_at > _CATALOGUE_TTL:
            try:
                response = await self._client.get("/models")
                response.raise_for_status()
                catalogue = response.json().get("data") or []
                self._models = rank_free_models(catalogue)
                self._sighted = {
                    m.get("id") for m in catalogue
                    if "image" in ((m.get("architecture") or {}).get("input_modalities") or [])
                }
                logger.info("free models, in order: %s", ", ".join(self._models[:6]))
            except (httpx.HTTPError, ValueError) as exc:
                logger.warning("could not read the model list: %s", exc)
            self._loaded_at = now
        order = [m for m in self._models if self._cooldown.get(m, 0) <= now]
        if self._pinned and (self._pinned.endswith(":free") or self._pinned == FREE_ROUTER):
            order = [self._pinned] + [m for m in order if m != self._pinned]
        # The random free router is the safety net, not the first choice.
        return order[:3] + ([FREE_ROUTER] if FREE_ROUTER not in order[:3] else [])

    def _payload(
        self, model: str, messages: List[Message], stream: bool, images: bool = False
    ) -> dict:
        return {
            "model": model,
            "messages": wire_messages(messages, images=images),
            "temperature": self._temperature,
            "max_tokens": self._max_tokens,
            "stream": stream,
            "reasoning": {"enabled": False},
            "provider": {"max_price": {"prompt": 0, "completion": 0}},
        }

    def _note_failure(self, model: str, response: httpx.Response) -> None:
        body = response.text[:300]
        logger.warning("%s -> HTTP %s %s", model, response.status_code, body)
        if response.status_code == 401:
            raise ProviderError("OpenRouter rejected the key - reconnect at /setup.")
        if response.status_code == 402 or (
            response.status_code == 429 and "per-day" in body.lower()
        ):
            raise DailyLimitReached("OpenRouter's free allowance for today is used up.")
        # Trying a busy model again costs a second of silence on every turn, so
        # each refusal in a row rests it for longer.
        again = self._refusals[model] = self._refusals.get(model, 0) + 1
        self._cooldown[model] = time.monotonic() + (
            min(1800, 60 * 3 ** (again - 1)) if response.status_code == 429 else 600
        )

    async def _post(
        self, model: str, messages: List[Message], images: bool = False
    ) -> httpx.Response:
        payload = self._payload(model, messages, stream=False, images=images)
        response = await self._client.post("/chat/completions", json=payload)
        if response.status_code == 400 and "reasoning" in response.text.lower():
            # A few models insist on thinking: let them, but hide it and leave
            # enough room for the actual answer afterwards.
            payload["reasoning"] = {"exclude": True, "effort": "low"}
            payload["max_tokens"] = self._max_tokens + 800
            response = await self._client.post("/chat/completions", json=payload)
        return response

    async def look(self, messages: List[Message]) -> Optional[str]:
        await self.candidates()  # make sure the catalogue is loaded
        asked = any(m.get("look") for m in messages)
        now = time.monotonic()
        ready = [
            m for m in self._models
            if m in self._sighted
            and self._cooldown.get(m, 0) <= now
            and self._blind_until.get(m, 0) <= now + (_RETRY_WHEN_ASKED if asked else 0)
        ][:4]
        if not ready:
            return None
        if not asked:
            # Just a glance: one model, one request, and no long wait.
            return await self._look_with(ready[0], messages, _GLANCE_BUDGET)
        # They asked, so whoever answers first wins.
        tasks = [
            asyncio.ensure_future(self._look_with(m, messages, _LOOK_BUDGET)) for m in ready
        ]
        try:
            for finished in asyncio.as_completed(tasks):
                text = await finished
                if text:
                    return text
            return None
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _look_with(
        self, model: str, messages: List[Message], budget: float
    ) -> Optional[str]:
        # A model can be fine with words while its picture side is down, so
        # failures here only rest its sight, longer each time.
        misses = self._misses.get(model, 0) + 1
        rest = time.monotonic() + min(900, 60 * 2 ** (misses - 1))
        try:
            response = await asyncio.wait_for(
                self._post(model, messages, images=True), timeout=budget
            )
            if response.status_code == 200:
                text = response.json()["choices"][0]["message"].get("content") or ""
                text = _THINK_BLOCK.sub("", text).strip()
                if text:
                    self._blind_until.pop(model, None)
                    self._misses.pop(model, None)
                    self.model = model
                    logger.info("%s answered with the camera picture", model)
                    return text
            logger.warning("%s could not look: HTTP %s", model, response.status_code)
        except (asyncio.TimeoutError, httpx.HTTPError):
            logger.warning("%s could not look: too slow", model)
        except (KeyError, IndexError, TypeError, ValueError):
            logger.warning("%s could not look: odd reply", model)
        self._misses[model], self._blind_until[model] = misses, rest
        return None

    async def chat(self, messages: List[Message]) -> str:
        if has_image(messages):
            text = await self.look(messages)
            if text:
                return text
        last_error = "no free model is available"
        deadline = time.monotonic() + _REPLY_BUDGET
        for model in await self.candidates():
            if time.monotonic() > deadline:
                break
            try:
                response = await self._post(model, messages)
                if response.status_code != 200:
                    self._note_failure(model, response)
                    last_error = f"HTTP {response.status_code}"
                    continue
                data = response.json()
                text = data["choices"][0]["message"].get("content") or ""
            except httpx.HTTPError as exc:
                last_error = str(exc) or type(exc).__name__
                self._cooldown[model] = time.monotonic() + 120
                continue
            except (KeyError, IndexError, TypeError, ValueError):
                last_error = f"unexpected reply from {model}"
                self._cooldown[model] = time.monotonic() + 600
                continue
            text = _THINK_BLOCK.sub("", text).strip()
            if text:
                self._refusals.pop(model, None)
                self.model = data.get("model") or model
                return text
            last_error = f"empty reply from {model}"
        raise ProviderError(f"OpenRouter: {last_error}")

    async def chat_stream(self, messages: List[Message]) -> AsyncIterator[str]:
        """Stream from the first model that answers; fail over before any text."""
        last_error = "no free model is available"
        for model in await self.candidates():
            started = False
            try:
                async with self._client.stream(
                    "POST", "/chat/completions", json=self._payload(model, messages, True)
                ) as response:
                    if response.status_code != 200:
                        await response.aread()
                        self._note_failure(model, response)
                        last_error = f"HTTP {response.status_code}"
                        continue
                    lines = response.aiter_lines().__aiter__()
                    asked_at = time.monotonic()
                    while True:
                        left = (
                            None if started
                            else asked_at + _FIRST_WORD_BUDGET - time.monotonic()
                        )
                        try:
                            line = await asyncio.wait_for(lines.__anext__(), left)
                        except StopAsyncIteration:
                            break
                        if not line.startswith("data:"):
                            continue
                        raw = line[5:].strip()
                        if not raw or raw == "[DONE]":
                            continue
                        try:
                            delta = json.loads(raw)["choices"][0]["delta"].get("content")
                        except (ValueError, KeyError, IndexError, TypeError):
                            continue
                        if delta:
                            started = True
                            self._refusals.pop(model, None)
                            self.model = model
                            yield delta
            except asyncio.TimeoutError:
                last_error = f"{model} kept us waiting"
                logger.warning("%s said nothing for %.0fs", model, _FIRST_WORD_BUDGET)
                self._cooldown[model] = time.monotonic() + 600
            except (asyncio.CancelledError, GeneratorExit):
                if not started:
                    # Overtaken by someone quicker, so do not start with it next time.
                    self._cooldown[model] = time.monotonic() + 120
                raise
            except httpx.HTTPError as exc:
                last_error = str(exc) or type(exc).__name__
                if started:
                    raise ProviderError(f"OpenRouter stream broke: {last_error}") from exc
            if started:
                return
        raise ProviderError(f"OpenRouter: {last_error}")

    async def aclose(self) -> None:
        await self._client.aclose()
