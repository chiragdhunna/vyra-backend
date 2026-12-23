"""Connect OpenRouter in one click, from this PC only.

OpenRouter will not hand out keys without the account owner agreeing, so the
backend opens OpenRouter's own approval page (OAuth with PKCE) and stores the
key it returns in ``.env``. Nobody has to copy or paste anything.
"""

import base64
import hashlib
import logging
import secrets
import time
from pathlib import Path
from typing import Dict, Tuple
from urllib.parse import urlencode

import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse

from ..config import get_settings, reset_settings_cache
from ..providers import reset_provider_cache

logger = logging.getLogger("vyra.setup")
setup_router = APIRouter(include_in_schema=False)

ENV_PATH = Path(__file__).resolve().parents[2] / ".env"
_pending: Dict[str, Tuple[str, float]] = {}  # state -> (verifier, expires)


def save_env_value(key: str, value: str, path: Path) -> None:
    """Set one key in ``.env``, leaving every other line as it was."""
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    entry = f"{key}={value}"
    for i, line in enumerate(lines):
        if line.split("=", 1)[0].strip() == key:
            lines[i] = entry
            break
    else:
        lines.append(entry)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _local_only(request: Request) -> None:
    """Phones and other LAN devices must not be able to swap the key."""
    if not request.client or request.client.host not in ("127.0.0.1", "::1"):
        raise HTTPException(403, "Open this page on the PC running the backend.")


def _page(title: str, body: str) -> HTMLResponse:
    return HTMLResponse(
        "<!doctype html><meta charset=utf-8><meta name=viewport "
        "content='width=device-width'><title>Companion setup</title><style>"
        "body{margin:0;min-height:100vh;display:grid;place-items:center;"
        "background:#171321;color:#f6f0ea;font:17px/1.6 system-ui}"
        "main{max-width:30rem;padding:2rem}h1{font-size:1.7rem;margin:0 0 .6rem}"
        "a{display:inline-block;margin-top:1rem;padding:.8rem 1.4rem;border-radius:"
        ".8rem;background:#ffb27a;color:#2a1a12;font-weight:600;"
        f"text-decoration:none}}</style><main><h1>{title}</h1>{body}</main>"
    )


@setup_router.get("/setup")
async def setup(request: Request) -> HTMLResponse:
    _local_only(request)
    if get_settings().openrouter_api_key:
        return _page(
            "You're connected",
            "<p>Free OpenRouter models are ready. Open the app and call someone.</p>"
            "<a href='/setup/openrouter'>Reconnect</a>",
        )
    return _page(
        "Connect your free brain",
        "<p>Sign in to OpenRouter and approve once. The key is saved on this PC, "
        "and only models that cost nothing are ever used.</p>"
        "<a href='/setup/openrouter'>Connect OpenRouter</a>",
    )


@setup_router.get("/setup/openrouter")
async def begin(request: Request) -> RedirectResponse:
    _local_only(request)
    now = time.monotonic()
    for old in [s for s, (_, expires) in _pending.items() if expires < now]:
        del _pending[old]
    verifier, state = secrets.token_urlsafe(48), secrets.token_urlsafe(16)
    _pending[state] = (verifier, now + 600)
    digest = hashlib.sha256(verifier.encode()).digest()
    query = urlencode(
        {
            "callback_url": f"http://localhost:{get_settings().port}/setup/callback",
            "code_challenge": base64.urlsafe_b64encode(digest).rstrip(b"=").decode(),
            "code_challenge_method": "S256",
            "state": state,
        }
    )
    return RedirectResponse(f"https://openrouter.ai/auth?{query}")


@setup_router.get("/setup/callback")
async def callback(request: Request, code: str = "", state: str = "") -> HTMLResponse:
    _local_only(request)
    verifier, expires = _pending.pop(state, ("", 0.0))
    if not code or not verifier or expires < time.monotonic():
        raise HTTPException(400, "This sign-in expired. Start again at /setup.")
    try:
        async with httpx.AsyncClient(timeout=20) as client:
            response = await client.post(
                "https://openrouter.ai/api/v1/auth/keys",
                json={
                    "code": code,
                    "code_verifier": verifier,
                    "code_challenge_method": "S256",
                },
            )
        response.raise_for_status()
        key = response.json()["key"]
    except (httpx.HTTPError, KeyError, ValueError) as exc:
        logger.error("key exchange failed: %s", type(exc).__name__)
        raise HTTPException(502, "OpenRouter did not return a key. Try /setup again.")
    save_env_value("OPENROUTER_API_KEY", key, ENV_PATH)
    reset_settings_cache()
    reset_provider_cache()
    logger.info("OpenRouter connected; key saved to .env")
    return _page("You're connected", "<p>All set. Open the app and call someone.</p>")
