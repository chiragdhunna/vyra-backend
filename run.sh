#!/usr/bin/env bash
# One-command start: venv -> deps -> .env -> server.
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -d .venv ]; then
  python3 -m venv .venv || python -m venv .venv
fi
# Windows (Git Bash) uses Scripts, Linux and macOS use bin.
# shellcheck disable=SC1091
if [ -f .venv/Scripts/activate ]; then
  source .venv/Scripts/activate
else
  source .venv/bin/activate
fi

pip install -q -r requirements.txt

if [ ! -f .env ]; then
  cp .env.example .env
  echo "Created .env from .env.example."
fi

# Whisper only when asked for: by default the phone does speech recognition,
# which keeps this PC free.
if grep -qiE '^STT_PROVIDER=whisper' .env; then
  pip install -q -r requirements-stt.txt || \
    echo "faster-whisper install failed - using on-device speech recognition."
fi

python -m app.main
