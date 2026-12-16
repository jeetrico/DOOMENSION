@echo off
cd /d "%~dp0"
title DOOMENSION - JEET BANERJEE
if not exist "venv\Scripts\python.exe" (
 echo Virtual environment missing. See README_DOOMENSION.txt.
 pause
 exit /b 1
)
"venv\Scripts\python.exe" hand_fx\hand_fx.py --live --panel-loop --panel-style stretch --width 1280 --height 720 --render-width 1920 --render-height 1080
if errorlevel 1 pause
