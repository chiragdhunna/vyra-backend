"""OpenRouter, restricted to models that cost nothing.

The model list is not hard-coded: free models appear and disappear weekly, so
we read OpenRouter's public catalogue, keep only entries whose every price is
zero, rank them for *spoken chat* (small and quick beats huge and slow), and
walk down the ranking when one is rate-limited or down.

``require_free`` is enforced twice: when picking models, and on every request
through ``provider.max_price = 0`` so OpenRouter itself refuses to bill.
"""

import json
import logging
import re
import time
from typing import AsyncIterator, Dict, List, Optional

import httpx

from .base import LLMProvider, Message, ProviderError, wire_messages

logger = logging.getLogger("vyra.openrouter")

BASE_URL = "https://openrouter.ai/api/v1"
FREE_ROUTER = "openrouter/free"
_CATALOGUE_TTL = 6 * 3600
_REPLY_BUDGET = 25.0  # seconds; past this another brain should have a go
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
        self._loaded_at = 0.0
        self._cooldown: Dict[str, float] = {}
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
                self._models = rank_free_models(response.json().get("data") or [])
                logger.info("free models, in order: %s", ", ".join(self._models[:6]))
            except (httpx.HTTPError, ValueError) as exc:
                logger.warning("could not read the model list: %s", exc)
            self._loaded_at = now
        order = [m for m in self._models if self._cooldown.get(m, 0) <= now]
        if self._pinned and (self._pinned.endswith(":free") or self._pinned == FREE_ROUTER):
            order = [self._pinned] + [m for m in order if m != self._pinned]
        # The random free router is the safety net, not the first choice.
        return order[:3] + ([FREE_ROUTER] if FREE_ROUTER not in order[:3] else [])

    def _payload(self, model: str, messages: List[Message], stream: bool) -> dict:
        return {
            "model": model,
            "messages": wire_messages(messages),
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
        self._cooldown[model] = time.monotonic() + (
            60 if response.status_code == 429 else 600
        )

    async def _post(self, model: str, messages: List[Message]) -> httpx.Response:
        payload = self._payload(model, messages, stream=False)
        response = await self._client.post("/chat/completions", json=payload)
        if response.status_code == 400 and "reasoning" in response.text.lower():
            # A few models insist on thinking: let them, but hide it and leave
            # enough room for the actual answer afterwards.
            payload["reasoning"] = {"exclude": True, "effort": "low"}
            payload["max_tokens"] = self._max_tokens + 800
            response = await self._client.post("/chat/completions", json=payload)
        return response

    async def chat(self, messages: List[Message]) -> str:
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
                    async for line in response.aiter_lines():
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
                            self.model = model
                            yield delta
            except httpx.HTTPError as exc:
                last_error = str(exc) or type(exc).__name__
                if started:
                    raise ProviderError(f"OpenRouter stream broke: {last_error}") from exc
            if started:
                return
        raise ProviderError(f"OpenRouter: {last_error}")

    async def aclose(self) -> None:
        await self._client.aclose()
