@echo off
cd /d "%~dp0"
if not exist venv (
  echo First run: setting up Python environment...
  python -m venv venv
  venv\Scripts\pip install -r requirements.txt
)
if not exist hand_landmarker.task (
  curl -L -o hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
)
venv\Scripts\python palmwalker.py %*
pause
