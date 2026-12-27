"""FastAPI application factory + uvicorn entrypoint.

Run it:

    python -m app.main            # reads host/port from .env
    uvicorn app.main:app --host 0.0.0.0 --port 8000
"""

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from . import __version__
from .api.routes import router
from .api.setup import setup_router
from .api.ws import ws_router
from .config import get_settings
from .local_ai import stop_local_ai
from .realtime.lines import close_lines
from .realtime.stt import build_stt
from .realtime.tts import record_openers

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
)


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Load speech recognition now, so the first words are not kept waiting.
    stt = build_stt(get_settings())
    warm = asyncio.ensure_future(stt.warm_up()) if stt else None
    recording = asyncio.ensure_future(record_openers(get_settings()))
    yield
    recording.cancel()
    if warm:
        warm.cancel()
    await close_lines()
    stop_local_ai()


def create_app() -> FastAPI:
    app = FastAPI(
        lifespan=lifespan,
        title="vyra-backend",
        version=__version__,
        description=(
            "The brain behind the Vyra companion app: swappable local "
            "(Ollama) or cloud LLMs, plus a realtime voice websocket with "
            "server-side turn-taking, barge-in and proactivity."
        ),
    )
    # The phone talks to us across the LAN; keep CORS permissive.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router)
    app.include_router(ws_router)
    app.include_router(setup_router)
    return app


app = create_app()


def run() -> None:  # pragma: no cover - thin wrapper
    import uvicorn

    settings = get_settings()
    if (
        settings.ai_provider.strip().lower() in ("auto", "openrouter")
        and not settings.openrouter_api_key
    ):
        url = f"http://localhost:{settings.port}/setup"
        logging.getLogger("vyra").info("Connect free OpenRouter models: %s", url)
        if settings.open_setup_in_browser:
            import threading
            import webbrowser

            threading.Timer(2.0, webbrowser.open, args=(url,)).start()
    uvicorn.run("app.main:app", host=settings.host, port=settings.port)


if __name__ == "__main__":  # pragma: no cover
    run()
