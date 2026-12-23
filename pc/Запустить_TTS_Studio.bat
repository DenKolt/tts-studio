@echo off
chcp 65001 >nul
title TTS Studio — Piper ^& Silero (CPU)
cd /d "%~dp0"
python main.py
if errorlevel 1 pause
