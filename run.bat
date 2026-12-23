@echo off
rem Double-click to start the backend on Windows.
cd /d "%~dp0"
if not exist .venv python -m venv .venv
call .venv\Scripts\activate.bat
pip install -q -r requirements.txt
if not exist .env copy .env.example .env >nul
rem Below-normal priority keeps the rest of the PC responsive.
start "companion-backend" /b /wait /belownormal python -m app.main
