<div align="center">

# 🧠 vyra-backend

### The brain behind **[Vyra](https://github.com/chiragdhunna/vyra)** — an AI companion that talks, listens, sees, and feels like a friend.

<img src="https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white" alt="Python"/>
<img src="https://img.shields.io/badge/FastAPI-realtime-009688?logo=fastapi&logoColor=white" alt="FastAPI"/>
<img src="https://img.shields.io/badge/LLM-Ollama%20%7C%20Gemini%20%7C%20OpenAI-8E75FF" alt="LLM"/>
<img src="https://img.shields.io/badge/Voice-Edge%20Neural%20TTS-E4574B" alt="TTS"/>
<img src="https://img.shields.io/badge/Ears-faster--whisper-4F6BD8" alt="STT"/>
<img src="https://img.shields.io/badge/Sight-moondream%20%7C%20llava-36D1A6" alt="Vision"/>
<img src="https://img.shields.io/badge/tests-69%20passing-brightgreen" alt="Tests"/>

<br/>

*Run this on the computer at your desk. Put your phone on the same Wi-Fi.*
*Vyra stops being "an app" and becomes **someone in the room**.*

</div>

---

## ✨ What she can do

| | Feature | How |
|---|---|---|
| 🗣️ | **Natural conversation** — she waits for you to finish, answers out loud, and you can **interrupt her mid-sentence** | server VAD + endpointing + barge-in |
| 🎙️ | **A real voice, not a robot** — neural female voice synthesized server-side | free Microsoft Edge neural voices |
| 👂 | **Streaming ears** — your mic streams continuously; no buttons, no turns | faster-whisper on your machine |
| 💬 | **She starts conversations** — opinionated mini-rants, callbacks to things *you* said, real questions, quick games | conversation-starter engine |
| 👁️ | **She notices you** — welcomes you back when you return, reacts to your smile, checks in when you look tired | on-device ML Kit labels |
| 🖼️ | **She can *see* you** *(with permission)* — what you're doing, holding, how you look | free online model, or local (moondream/llava) |
| 🎭 | **Emotions & gestures** — every reply carries an emotion tag; she waves hello, laughs, stretches | `[emotion: X]` contract + gesture events |
| 🔒 | **Local-first & private** — run a local LLM, keep every word on your LAN. Camera pictures leave it only if you allow online sight | Ollama + LAN-only design |
| 🔁 | **One `.env` switch for the brain** — local ↔ cloud without touching code | provider factory |

---

## 🏗️ How it works

```mermaid
flowchart LR
    subgraph PHONE["Vyra app - Flutter phone"]
        MIC["Mic<br/>PCM16 stream"]
        CAM["Camera<br/>ML Kit labels + tiny frames"]
        AVATAR["Anime avatar<br/>lips, emotions, gestures"]
        SPK["Speaker<br/>her neural voice"]
    end
    subgraph BACKEND["vyra-backend - this repo"]
        VAD["VAD + endpointing<br/>+ barge-in"]
        STT["faster-whisper<br/>ears"]
        SOUL["Conversation brain<br/>starters, vision reactions, emotions"]
        LLM["LLM switch<br/>ollama / gemini / openai / echo"]
        TTS["Edge neural TTS<br/>voice"]
        SIGHT["Vision LLM glimpse<br/>moondream / llava, optional"]
    end
    MIC -->|ws audio| VAD
    VAD --> STT
    STT --> SOUL
    CAM -->|ws labels + frames| SIGHT
    SIGHT --> SOUL
    SOUL --> LLM
    LLM --> SOUL
    SOUL --> TTS
    TTS -->|ws mp3 + emotion + gesture| SPK
    TTS --> AVATAR
```

**Why a backend at all?** Three things a phone can't do alone: run a real local LLM (Ollama lives here), keep API keys out of the APK, and stream-listen *while speaking* so you can interrupt her like a real person (on-device speech recognizers are strictly turn-based).

---

## 🚀 Quickstart

### 1 — Run the backend (this machine)

```bash
git clone https://github.com/chiragdhunna/vyra-backend.git
cd vyra-backend
./run.sh          # venv → deps → .env → server on 0.0.0.0:8000
```

<details>
<summary>🪟 <b>Windows (manual steps)</b></summary>

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -r requirements-stt.txt   # streaming ears (recommended)
copy .env.example .env
python -m app.main
```
</details>

### 2 — Pick a brain (free by default)

`AI_PROVIDER=auto` tries, in order:

1. **OpenRouter free models.** No load on this PC. On first start the backend opens `http://localhost:8000/setup`; approve once and the key is saved to `.env`. Free models are read from OpenRouter's live list, ranked, and rotated when one is busy. Every request is capped at a price of zero.
2. **The model on this PC's graphics card**, if you installed one ([below](#eyes-of-their-own-recommended)). It also steps in whenever the online model takes longer than 2.5 seconds to begin.
3. **A small Ollama model** (`qwen3:0.6b`, about 0.5 GB), if [Ollama](https://ollama.com) is running: `ollama pull qwen3:0.6b`.
4. **Gemini**, only if `GEMINI_API_KEY` is set. Turn off with `GEMINI_FALLBACK=false`. Keep billing disabled on that Google project to stay free.

OpenRouter's free tier allows 20 requests a minute and 50 a day (1000 a day once an account has ever bought 10 credits).

To use a single provider, set `AI_PROVIDER` to `openrouter`, `ollama`, `gemini`, `openai` or `echo`.

#### Keeping the PC responsive

The phone streams its mic continuously and Whisper (`base.en`) transcribes it here, on two CPU threads, for about a second after each sentence. That keeps the mic steadily open and lets you interrupt by voice. `STT_PROVIDER=client` moves recognition to the phone instead, but Android's recognizer stops and restarts between sentences. `run.bat` starts the server at below-normal priority.

#### Characters

Vyra, Kaito, Mirei, Sora and Taren live in [`app/characters.py`](app/characters.py); shared conversation rules are in [`app/personality.py`](app/personality.py). Clients pick one with `character` in `/chat` or `session.start`.

### 3 — Pair the phone

1. Phone and PC on the **same Wi-Fi**.
2. Find this machine's LAN IP → `ipconfig` (Windows) / `ip a` (Linux) / `ipconfig getifaddr en0` (macOS).
3. Allow TCP **8000** through the OS firewall.
4. In the **Vyra app's** `.env`: `VYRA_BACKEND_URL=http://<PC-IP>:8000`

✅ **Sanity check:** open `http://<PC-IP>:8000/healthz` in the phone's browser — you should see `{"status":"ok"}`.

---

## 🎙️ Her voice — neural, not robotic

### Voices on your own PC

A sentence takes the online voices 1 to 3.5 s. [Supertonic 2](https://huggingface.co/Supertone/supertonic-2) makes one here in about 0.4 s on two processor threads, so when it is installed it speaks for all five and the online voices are only the backup.

1. `pip install -r requirements-voice.txt`
2. From that page, save the `onnx` and `voice_styles` folders (260 MB) into `local_ai/voices/supertonic/`.

Each character's voice and pace are `local_voice` and `local_speed` in `app/characters.py`; F1 to F5 and M1 to M5 are available. The model is under the OpenRAIL-M licence, which is free but rules out some harmful uses. To go back to the online voices, set `TTS_PROVIDER=edge`.

### Online voices

Lines are synthesized **server-side** with free Microsoft Edge neural voices and streamed to the phone as MP3. If synthesis ever fails (offline machine, throttling), the phone silently falls back to device TTS *for that one line* — she never goes mute.

```env
TTS_PROVIDER=auto                  # auto | edge | device
EDGE_TTS_VOICE=en-US-AvaMultilingualNeural   # Vyra only; the rest are in characters.py
```

| Voice | Character |
|---|---|
| `en-US-AvaMultilingualNeural` | conversational, caring *(default)* |
| `en-US-EmmaMultilingualNeural` | cheerful, conversational |
| `en-US-JennyNeural` | warm, friendly |
| `en-US-AriaNeural` | expressive, lively |
| `en-US-AnaNeural` | younger, brighter |
| `en-GB-MaisieNeural` | British, young |

*Full catalog:* `edge-tts --list-voices`

**Answering at once.** Making a new sentence and its voice takes a second or two, so they do what people do: start with "Oh no." or "Hmm, let me think." and carry on from there. These openers are recorded once per character, in the background the first time the server runs, and kept in `voice_cache/` (safe to delete). The first sound comes about 0.6 s after you stop. The log shows both times for every answer. `QUICK_OPENERS=false` turns this off.

Speed and pitch shift slightly with the mood of each reply. With an app that sends `can_stream`, a reply is spoken **sentence by sentence while it is still being written**, so they start answering sooner.

### 🤝 Talking over each other

- Talk over them and they pause at once, then stop if you carry on. They are told exactly how much you heard, so they can go back to their point, or drop it.
- "Mm-hm", "yeah" and laughter do not stop them. Near the end of a line they count as an answer.
- A cough pauses them; they carry on from the same syllable.

---

## 💬 She starts conversations (not "how was your day?")

When you go quiet, the **starter engine** picks a mode — weighted, never the same twice in a row, with jittered + escalating spacing so it feels organic:

| Mode | What she does |
|---|---|
| 🔁 **Callback** | brings back something *you actually said* earlier |
| 🔥 **Rant** | a spontaneous opinionated mini-rant from 25 topic seeds — then asks your take |
| ❓ **Question** | a genuinely interesting question (favorites, dreams, hot takes) |
| 🎲 **Game** | would-you-rather / agree-or-disagree — she picks a side too |
| 💜 **Check-in** | the gentle "hey, you okay?" (lowest weight) |

**Honesty rule baked into every starter:** her opinions are hers — she never fabricates real-world news or invents shared memories.

---

## 👁️ Jarvis mode — she notices, and acts on it

Tiny on-device labels (presence · smile · eyes-open) flow in continuously. She reacts *situationally*, with cooldowns so she's observant, not creepy:

| You… | She… |
|---|---|
| step away 45s+ and come back | welcomes you back — waving 👋 |
| smile | notices and wonders what's up 😊 |
| look tired (heavy eyes, 15s sustained) | gently checks in — with a sleepy stretch 🥱 |
| ask her to "make an angry face" | plays along AND her face actually does it 😠 |

### 🖼️ Actual sight

Ask "what am I doing?" and they look. The app asks your permission once; after that, the newest small camera picture travels with what you say, so it costs no extra requests. When you go quiet they may notice your expression or what you are up to, and ask.

**Those pictures leave your network:** they go to the online model that answers (OpenRouter's free models, or Gemini if you add a key), and free services may keep what they receive. This backend never saves them. Set `CAMERA_SIGHT=false` to switch it off here.

Free picture models on OpenRouter are often overloaded. If nobody can look, they say so instead of guessing. A free `GEMINI_API_KEY` in `.env` makes it reliable.

#### Eyes of their own (recommended)

With a graphics card of 4 GB or more, a small model on this PC does the looking, all through the call. Pictures then **never leave your home**, there is no daily limit, and the same model answers when the online ones are slow or used up.

1. Unpack a [llama.cpp release](https://github.com/ggml-org/llama.cpp/releases) (the Vulkan build works with any card) into `local_ai/bin/`.
2. From [Qwen3.5-2B-GGUF](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF) save `Qwen3.5-2B-Q4_K_M.gguf` as `local_ai/models/qwen3.5-2b.gguf` and `mmproj-F16.gguf` as `local_ai/models/qwen3.5-2b-mmproj.gguf` (2 GB together).
3. Restart the backend.

It starts with the first call, uses about 2.3 GB on the card, and lets go of it five minutes after the last one. A look takes one to two seconds. The phone only sends a picture when something in view has changed.

They keep a short journal in words ("eating, looks tired; earlier: typing"), for that call only. It shapes what they say, and when things go quiet they may remark on a change, at most every 40 seconds. That description, not the picture, is part of what the online model reads. `LOCAL_AI=false` turns all of this off.

Ollama works too, with a glance every 20 seconds: `ollama pull moondream`, then `VISION_LLM_MODEL=moondream`.

---

## 🔌 API reference

### REST

| Endpoint | Purpose |
|---|---|
| `GET /healthz` | liveness (always open) |
| `GET /config` | active provider/model, STT mode, emotions |
| `POST /chat` | stateless chat: `{messages, user_name?, vision?}` → `{text, emotion, provider, model}` |
| `POST /chat/stream` | same, as SSE (`delta`… then `done`) |
| `GET /docs` | interactive OpenAPI |

<details>
<summary>📡 <b>WebSocket <code>/realtime</code> — full protocol</b></summary>

Text frames = JSON events. Binary frames = raw mic audio (PCM16 mono LE @ 16 kHz).

**Client → server**

| Event | Payload | Meaning |
|---|---|---|
| `session.start` | `user_name?, sample_rate, greet, client_stt` | begin a session (first frame) |
| *(binary)* | PCM16 @ 16 kHz | continuous mic audio |
| `vision.state` | `present, smiling, eyes_open` | on-device ML Kit labels |
| `vision.frame` | `jpeg_b64` | one downscaled glimpse frame |
| `user.text` | `text` | final transcript (client-STT mode) |
| `tts.state` | `playing` | phone's playback started / finished |
| `mic.state` | `muted` | user muted / unmuted |
| `ping` | | keepalive |

**Server → client**

| Event | Payload | Meaning |
|---|---|---|
| `session.ready` | `provider, model, stt, tts, vision_frames, vision_frame_interval` | capabilities handshake |
| `state` | `listening \| thinking \| speaking \| idle` | her state machine |
| `user.final` | `text` | what she heard (server STT) |
| `assistant.say` | `id, text, emotion, gesture, proactive` | speak this + animate |
| `assistant.audio` | `id, format, audio_b64` | her neural voice (empty = use device TTS) |
| `tts.hold` / `tts.resume` | `id` | maybe you are talking: pause · false alarm: carry on |
| `tts.interrupt` | `id` | **barge-in**: stop speaking NOW |
| `scene.do` | `activity` | act this out now (`dance`, `cook`, …, `stop`) |
| `vision.look` | | send one camera picture now |
| `error` | `message` | non-fatal problem |
| `pong` | | keepalive reply |

**A session in one glance:**

```mermaid
sequenceDiagram
    participant P as Phone
    participant B as Backend
    P->>B: session.start
    B->>P: session.ready + state listening
    B->>P: assistant.say "Hey, you're here!" (wave) + assistant.audio
    P->>B: mic audio stream...
    B->>P: user.final "so how was your day?"
    B->>P: state thinking, then speaking
    B->>P: assistant.say (emotion happy) + assistant.audio
    Note over P,B: you talk over her...
    B->>P: tts.interrupt + state listening
```
</details>

<details>
<summary>⚙️ <b>Configuration reference — every <code>.env</code> knob</b></summary>

| Key | Default | Meaning |
|---|---|---|
| **Brain** | | |
| `AI_PROVIDER` | `auto` | `auto` · `openrouter` · `ollama` · `gemini` · `openai` · `echo` |
| `OLLAMA_HOST` / `OLLAMA_MODEL` | `localhost:11434` / `qwen3:0.6b` | local model |
| `GEMINI_API_KEY` / `GEMINI_MODEL` | — / `gemini-2.5-flash` | Google cloud |
| `OPENAI_API_KEY` / `OPENAI_MODEL` / `OPENAI_BASE_URL` | — / `gpt-4o-mini` / api.openai.com | OpenAI-compatible |
| `LLM_TEMPERATURE` / `LLM_TIMEOUT_SECONDS` / `MAX_HISTORY_TURNS` | `0.9` / `120` / `24` | generation |
| **Server** | | |
| `HOST` / `PORT` | `0.0.0.0` / `8000` | listen on the LAN |
| `VYRA_API_KEY` | *(empty)* | optional shared secret (`X-Vyra-Key` / `?key=`) |
| **Voice** | | |
| `TTS_PROVIDER` | `auto` | `auto` (this PC if installed, else online) · `edge` (online) · `device` |
| `LOCAL_VOICE_THREADS` | `2` | processor threads for voices made on this PC |
| `EDGE_TTS_VOICE` / `RATE` / `PITCH` | `en-US-JennyNeural` / `+4%` / `+18Hz` | voice character |
| **Ears** | | |
| `STT_PROVIDER` | `whisper` | `whisper` · `client` |
| `WHISPER_MODEL` / `WHISPER_DEVICE` | `base.en` / `cpu` | ⚠️ `cpu` is the safe default — broken CUDA can hang |
| `STT_TIMEOUT_SECONDS` | `20` | a wedged native call can't freeze a session |
| `VAD_END_SILENCE_MS` | `700` | pause length that ends your turn |
| `VAD_QUICK_END_MS` | `450` | shorter pause that is enough after a whole sentence; `0` = off |
| `VAD_START_MS` / `VAD_MIN_RMS` | `100` / `0.010` | speech detection |
| `VAD_ENGINE` | `neural` | `neural` hears quiet voices · `energy` = loudness only |
| `BARGE_MIN_MS` | `160` | how long you must talk over her to interrupt |
| **Sight** | | |
| `CAMERA_SIGHT` | `true` | pictures go with your words to the online model, once allowed in the app |
| `VISION_LLM_MODEL` | *(empty = off)* | `moondream` · `llava` (via Ollama) |
| `VISION_FRAME_INTERVAL_SECONDS` | `20` | glimpse cadence |
| **Companionship** | | |
| `GREET_ON_CONNECT` / `GREETING_DELAY_SECONDS` | `true` / `3` | she says hi first |
| `PROACTIVE_IDLE_SECONDS` / `PROACTIVE_MAX_NUDGES` | `45` / `3` | starter pacing (jittered, escalating) |
| `VISION_REACTIONS` | `true` | Jarvis-mode reactions |
| `WELCOME_BACK_AFTER_SECONDS` / `VISION_REACT_COOLDOWN_SECONDS` | `45` / `90` | return + smile reactions |
| `TIRED_EYES_THRESHOLD` / `TIRED_AFTER_SECONDS` / `TIRED_REACT_COOLDOWN_SECONDS` | `0.4` / `15` / `600` | tired check-in |
</details>

---

## 🗂️ Project layout

```text
app/
├── main.py            FastAPI factory + uvicorn entrypoint
├── config.py          every .env knob, typed (pydantic-settings)
├── personality.py     Vyra's soul: system prompt + [emotion: X] contract
├── starters.py        conversation-starter engine (rants, callbacks, games…)
├── conversation.py    prompt assembly · history window · vision context
├── schemas.py         REST/WS models
├── providers/         one LLM contract → ollama · gemini · openai · echo
├── api/
│   ├── routes.py      /chat · /chat/stream · /config · /healthz
│   └── ws.py          /realtime endpoint
└── realtime/
    ├── vad.py         energy VAD + endpointing + barge-in mode
    ├── stt.py         faster-whisper (shared engine, GPU→CPU auto-fallback)
    ├── tts.py         Edge neural voice (per-line device fallback)
    ├── sight.py       vision-LLM glimpses (privacy-first)
    ├── session.py     the state machine that makes her feel alive
    └── protocol.py    event reference
tests/                 69 tests: unit → providers → REST/SSE → full WS voice loops
ci/ci.yml              GitHub Actions pipeline (see below)
```

---

## 🧪 Tests & CI

```bash
pip install -r requirements-dev.txt
pytest -q          # 69 tests, ~4s — no network, keys, or models needed
```

The suite drives the **entire realtime loop over a real websocket**: synthesized PCM in → VAD endpointing → (fake) STT → (echo) LLM → say/audio events out — plus barge-in, greetings, welcome-backs, tired check-ins, starter variety, hallucination filtering, provider wire-formats, SSE streaming, and auth.

**CI** (`ci/ci.yml`): pytest matrix (Python 3.11 + 3.13) on every **PR**, every **push to `main`**, and **manual dispatch** — plus a boot-and-REST smoke job that must pass before anything ships.

> ⚠️ **One-time setup:** the automation that built this repo couldn't write workflow files (GitHub token scope). Enable CI with:
> ```bash
> git mv ci/ci.yml .github/workflows/ci.yml && git commit -m "ci: enable workflow" && git push
> ```

---

## 🔧 Troubleshooting

| Symptom | Fix |
|---|---|
| Phone says "reaching my brain…" | same Wi-Fi? firewall port 8000? test `http://<PC-IP>:8000/healthz` in the phone browser |
| "couldn't reach my brain" spoken aloud | the LLM hop failed — `ollama list` (is the model pulled?), or check the key. Logs now say exactly why |
| She can't hear you | install ears: `pip install -r requirements-stt.txt`; keep `WHISPER_DEVICE=cpu` |
| Robotic voice | `TTS_PROVIDER=edge` needs internet on the PC; check logs for `edge-tts failed` |
| She mis-hears words | try `WHISPER_MODEL=small.en` (better accuracy, still CPU-realtime on most machines) |
| Cuts you off / waits too long | tune `VAD_END_SILENCE_MS` (higher = more patience) |

Every turn is narrated in the logs: `heard (2.3s): '…'` → `llm raw (95 chars): '…'` — one glance tells you which hop misbehaved.

---

## 🗺️ Roadmap

- [x] LLM switch (local Ollama ↔ cloud) via `.env`
- [x] Realtime voice loop: VAD, streaming ears, **barge-in**
- [x] Neural voice (Edge TTS, per-line fallback)
- [x] Conversation starters: rants · callbacks · questions · games
- [x] Jarvis mode: welcome-back · smile · tired reactions (+ optional vision LLM sight)
- [x] Emotions + gestures (`wave`, `laugh`, `stretch`, `lean`)
- [ ] Long-term memory across sessions
- [ ] Fully-local neural TTS (Piper / Kokoro)
- [ ] Wake-word ("Vyra?")

---

<div align="center">

**Companion app:** [github.com/chiragdhunna/vyra](https://github.com/chiragdhunna/vyra) 📱

*Built to make a phone on a desk feel like someone in the room.* 💜

</div>
