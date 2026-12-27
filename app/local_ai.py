"""A small model of our own, on this PC's graphics card.

It is the character's eyes (it looks at the camera pictures, which therefore
never leave the house) and their spare brain when the free online models are
used up. It runs in a separate ``llama-server`` process that starts with the
first call and frees the graphics card again a few minutes after the last one.

Files live in ``local_ai/``: ``bin/llama-server`` and, in ``models/``, a
``<name>.gguf`` next to its ``<name>-mmproj.gguf``. No files, no local model.
"""

import asyncio
import atexit
import json
import logging
import os
import re
import subprocess
from pathlib import Path
from typing import AsyncIterator, List, Optional, Tuple

import httpx

from .config import Settings

logger = logging.getLogger("vyra.local")

ROOT = Path(__file__).resolve().parent.parent
_WEAK_GRAPHICS = re.compile(r"intel|uhd|iris|llvmpipe|microsoft basic", re.IGNORECASE)


class LocalAiError(RuntimeError):
    """The local model is missing, still starting, or gave no answer."""


def find_files(folder: Path, wanted: str = "") -> Optional[Tuple[Path, Path, Path]]:
    """``(server, model, eyes)`` when everything needed is there."""
    server = next(
        (p for p in (folder / "bin" / "llama-server.exe", folder / "bin" / "llama-server")
         if p.is_file()),
        None,
    )
    if server is None:
        return None
    for model in sorted((folder / "models").glob("*.gguf"), key=lambda p: -p.stat().st_size):
        eyes = model.with_name(f"{model.stem}-mmproj.gguf")
        if eyes.is_file() and (not wanted or model.stem == wanted):
            return server, model, eyes
    return None


def pick_device(listing: str) -> Optional[str]:
    """The real graphics card in ``--list-devices`` output, if there is one."""
    for name, description in re.findall(r"^\s*(\w+\d+):\s*(.+)$", listing, re.MULTILINE):
        if not _WEAK_GRAPHICS.search(description):
            return name
    return None


class LocalAi:
    """Starts the model when first needed and talks to it."""

    def __init__(self, files: Tuple[Path, Path, Path], settings: Settings) -> None:
        self._server, self._weights, self._eyes = files
        self._settings = settings
        self.model = self._weights.stem
        self._process: Optional[subprocess.Popen] = None
        self._starting: Optional[asyncio.Task] = None
        self._broken = False
        self._client = httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{settings.local_ai_port}", timeout=40.0
        )
        atexit.register(self.stop)

    @property
    def usable(self) -> bool:
        return not self._broken

    async def _healthy(self) -> bool:
        try:
            return (await self._client.get("/health", timeout=2.0)).status_code == 200
        except httpx.HTTPError:
            return False

    async def ready(self) -> None:
        """Make sure it is running. Many callers share one start."""
        if self._broken:
            raise LocalAiError("the local model could not start")
        if self._process is not None and self._process.poll() is None and self._starting is None:
            return
        if self._starting is None:
            self._starting = asyncio.ensure_future(self._start())
        task = self._starting
        try:
            await asyncio.shield(task)
        finally:
            if task.done():
                self._starting = None

    async def _start(self) -> None:
        if await self._healthy():
            return  # one is still running from before a restart
        loop = asyncio.get_running_loop()
        device = self._settings.local_ai_device
        if device == "auto":
            listing = await loop.run_in_executor(None, self._list_devices)
            device = pick_device(listing) or ""
            if not device:
                # On the processor it would slow the whole PC down.
                self._broken = True
                raise LocalAiError("no graphics card to run the local model on")
        command = [
            str(self._server), "-m", str(self._weights), "--mmproj", str(self._eyes),
            "--device", device, "--mmproj-device", device,
            "-ngl", "99", "--fit", "off",  # its own guess left everything on the processor
            "--host", "127.0.0.1", "--port", str(self._settings.local_ai_port),
            "-c", str(self._settings.local_ai_context), "-np", "2",
            "-t", "2", "--prio", "-1", "--poll", "0",
            "--image-max-tokens", "280", "--cache-ram", "0",
            "--reasoning", "off", "--jinja", "--no-ui",
            "--sleep-idle-seconds", str(self._settings.local_ai_idle_seconds),
        ]
        logger.info("starting the local model %s on %s", self.model, device)
        with open(self._server.parent.parent / "server.log", "wb") as log:
            self._process = subprocess.Popen(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        for _ in range(240):
            await asyncio.sleep(0.5)
            if self._process.poll() is not None:
                break
            if await self._healthy():
                logger.info("the local model is ready")
                return
        self.stop()
        self._broken = True
        raise LocalAiError("the local model could not start; see local_ai/server.log")

    def _list_devices(self) -> str:
        done = subprocess.run(
            [str(self._server), "--list-devices"],
            capture_output=True,
            text=True,
            timeout=60,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return done.stdout + done.stderr

    async def wake(self) -> None:
        """Have it loaded before it is needed. A nudge now and then is enough:
        it goes back to sleep by itself."""
        await self.complete([{"role": "user", "content": "Hi"}], max_tokens=1, timeout=90)

    async def complete(
        self,
        messages: List[dict],
        max_tokens: int = 160,
        temperature: float = 0.2,
        schema: Optional[dict] = None,
        slot: int = 0,
        timeout: float = 30.0,
    ) -> str:
        """One answer. Looking and talking each keep a slot, so neither has to
        re-read its instructions every time the other has been busy."""
        await self.ready()
        payload = {
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "id_slot": slot,
            "cache_prompt": True,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if schema:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "answer", "schema": schema},
            }
        try:
            response = await self._client.post(
                "/v1/chat/completions", json=payload, timeout=timeout
            )
            response.raise_for_status()
            text = response.json()["choices"][0]["message"]["content"]
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
            raise LocalAiError(f"no answer from the local model: {exc!r}") from exc
        return (text or "").strip()

    async def stream(
        self,
        messages: List[dict],
        max_tokens: int = 160,
        temperature: float = 0.2,
        slot: int = 0,
        timeout: float = 30.0,
    ) -> AsyncIterator[str]:
        """The answer, in pieces as it is written."""
        await self.ready()
        payload = {
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "id_slot": slot,
            "cache_prompt": True,
            "stream": True,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        try:
            async with self._client.stream(
                "POST", "/v1/chat/completions", json=payload, timeout=timeout
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                        continue
                    choices = json.loads(line[5:]).get("choices") or [{}]
                    piece = (choices[0].get("delta") or {}).get("content")
                    if piece:
                        yield piece
        except (httpx.HTTPError, AttributeError, TypeError, ValueError) as exc:
            raise LocalAiError(f"no answer from the local model: {exc!r}") from exc

    def stop(self) -> None:
        process, self._process = self._process, None
        if process is not None and process.poll() is None:
            process.terminate()


_shared: Optional[LocalAi] = None


def get_local_ai(settings: Settings) -> Optional[LocalAi]:
    """The one local model, or None when it is off, missing or broken."""
    global _shared
    if not settings.local_ai:
        return None
    if _shared is None:
        folder = Path(os.path.expanduser(settings.local_ai_dir))
        files = find_files(folder if folder.is_absolute() else ROOT / folder,
                           settings.local_ai_model.strip())
        if files is None:
            return None
        _shared = LocalAi(files, settings)
    return _shared if _shared.usable else None


def stop_local_ai() -> None:
    global _shared
    if _shared is not None:
        _shared.stop()
    _shared = None
