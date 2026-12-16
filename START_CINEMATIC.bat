@echo off
cd /d "%~dp0"
title DOOMENSION - JEET BANERJEE
if not exist "venv\Scripts\python.exe" (
 echo Virtual environment missing. See README_DOOMENSION.txt.
 pause
 exit /b 1
)
"venv\Scripts\python.exe" hand_fx\hand_fx.py --live --panel-loop --panel-style stretch --width 1920 --height 1080 --render-width 3840 --render-height 2160
if errorlevel 1 pause
