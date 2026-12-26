"""Websocket endpoint: wires a connection to a :class:`RealtimeSession`."""

import json
import logging

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from ..characters import get_character
from ..config import get_settings
from ..providers import get_llm_provider
from ..realtime.session import RealtimeSession
from ..realtime.sight import build_sight
from ..realtime.stt import build_stt
from ..realtime.tts import build_tts
from ..schemas import VisionContext

logger = logging.getLogger("vyra.ws")

ws_router = APIRouter()


def _number(value, default: float, low: float, high: float) -> float:
    """Phones send odd things; a bad number must not end the call."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return min(high, max(low, number)) if number == number else default


def _earlier_turns(raw) -> list:
    turns = []
    for item in raw if isinstance(raw, list) else []:
        if isinstance(item, dict) and item.get("role") in ("user", "assistant"):
            text = str(item.get("content") or "").strip()[:2000]
            if text:
                turns.append((item["role"], text))
    return turns[-24:]


@ws_router.websocket("/realtime")
async def realtime(ws: WebSocket) -> None:
    settings = get_settings()

    # Auth: ?key=... or X-Vyra-Key header, only when a key is configured.
    if settings.auth_enabled:
        supplied = ws.query_params.get("key", "") or ws.headers.get("x-vyra-key", "")
        if supplied != settings.vyra_api_key:
            await ws.close(code=4401, reason="invalid key")
            return

    await ws.accept()

    # First frame must be session.start (tolerate a leading ping).
    start = None
    try:
        while start is None:
            first = await ws.receive_json()
            if first.get("type") == "session.start":
                start = first
            elif first.get("type") == "ping":
                await ws.send_json({"type": "pong"})
            else:
                await ws.close(code=4400, reason="expected session.start")
                return
    except WebSocketDisconnect:
        return
    except Exception:
        await ws.close(code=4400, reason="expected session.start JSON")
        return

    async def safe_send(payload: dict) -> None:
        # Session tasks (speak-timeout, proactivity, STT errors) can fire
        # after the phone dropped/reconnected; a dead socket must never
        # crash the session or spam ASGI 'send after close' errors.
        try:
            await ws.send_json(payload)
        except Exception:  # noqa: BLE001 - socket gone, drop quietly
            pass

    session = RealtimeSession(
        send=safe_send,
        settings=settings,
        provider=get_llm_provider(),
        stt=build_stt(settings),
        tts=build_tts(settings, get_character(str(start.get("character") or ""))),
        sight=build_sight(settings),
        user_name=str(start.get("user_name") or "").strip()[:60] or None,
        sample_rate=int(_number(start.get("sample_rate"), 16000, 8000, 48000)),
        greet=bool(start.get("greet", True)),
        client_stt=bool(start.get("client_stt", False)),
        can_hold=bool(start.get("can_hold", False)),
        can_stream=bool(start.get("can_stream", False)),
        character_id=str(start.get("character") or "") or None,
        earlier=_earlier_turns(start.get("history")),
    )
    await session.start()

    try:
        while True:
            frame = await ws.receive()
            if frame.get("type") == "websocket.disconnect":
                break
            if frame.get("bytes") is not None:
                await session.on_audio(frame["bytes"])
                continue
            text = frame.get("text")
            if not text:
                continue
            try:
                event = json.loads(text)
            except json.JSONDecodeError:
                continue
            if not isinstance(event, dict):
                continue
            kind = event.get("type")
            if kind == "user.text":
                await session.on_user_text(str(event.get("text") or ""))
            elif kind == "vision.state":
                await session.on_vision(
                    VisionContext(
                        present=bool(event.get("present", False)),
                        smiling=bool(event.get("smiling", False)),
                        eyes_open=_number(event.get("eyes_open"), 1.0, 0.0, 1.0),
                    )
                )
            elif kind == "vision.frame":
                await session.on_vision_frame(str(event.get("jpeg_b64", "")))
            elif kind == "tts.state":
                line = event.get("id")
                await session.on_tts_state(
                    bool(event.get("playing", False)),
                    line if isinstance(line, int) else None,
                )
            elif kind == "mic.state":
                await session.on_mic_state(bool(event.get("muted", False)))
            elif kind == "scene.state":
                session.on_scene(str(event.get("activity", "")))
            elif kind == "ping":
                await ws.send_json({"type": "pong"})
    except WebSocketDisconnect:
        pass
    except Exception as exc:  # noqa: BLE001 - log and drop the connection
        logger.error("realtime session error: %s", exc, exc_info=True)
    finally:
        await session.close()
