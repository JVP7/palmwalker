#!/bin/bash
cd "$(dirname "$0")"
if [ ! -d venv ]; then
  echo "First run: setting up Python environment..."
  python3 -m venv venv || { echo "Python 3 is required: https://www.python.org/downloads/"; read -p "Press Enter to close"; exit 1; }
  ./venv/bin/pip install --upgrade pip -q
  ./venv/bin/pip install -r requirements.txt -q
fi
if [ ! -f hand_landmarker.task ]; then
  echo "Downloading the MediaPipe hand model..."
  curl -L -o hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
fi
echo "Starting Palmwalker (c = calibrate, r = reset, q = quit). Glove is optional: without it the app still runs."
./venv/bin/python palmwalker.py "$@"
read -p "Press Enter to close"
