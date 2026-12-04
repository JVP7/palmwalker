# Palmwalker

A four-legged creature trained with reinforcement learning (PPO, MuJoCo) walks on your palm, tracked live by a webcam with MediaPipe. A haptic glove with 8 LRA motors (DRV2605L drivers behind a PCA9548 I2C mux, ESP32 Feather) buzzes the part of your palm under each footstep.

## Run
Requires Python 3.12 or newer and a webcam. Tested with:

- Python 3.13.7
- gymnasium 1.4.0
- mediapipe 1.2.3
- mujoco 4.0.1
- numpy 2.5.5
- opencv-python 5.1.0.95
- pyserial 3.5

These versions are pinned in `requirements.txt`.

    git clone https://github.com/JVP7/palmwalker.git
    cd palmwalker

- **Mac:** double-click `run_palmwalker.command` (right-click > Open the first time).
- **Windows:** double-click `run_palmwalker.bat`.

The first run installs everything (a few minutes). Or run it by hand:

    python3 -m venv venv && source venv/bin/activate
    pip install -r requirements.txt
    python palmwalker.py          # laptop camera
    python palmwalker.py 1        # second camera (e.g. iPhone Continuity Camera)

Hold your palm toward the camera and press `c` to calibrate. Tilt your hand to steer, point at your palm with your other hand to send the creature there, close your fist to burst it into particles.

The glove is optional: if no ESP32 is plugged in, the app runs without haptics.

## Files
- `palmwalker.py` live app (tracking, simulation, rendering, glove output)
- `palm_env.py`, `creature.xml` Gymnasium environment and MuJoCo creature used for training
- `policy.npz` trained policy weights (run with numpy, no PyTorch needed)
- `firmware/` ESP32 sketch that drives the 8 haptic motors
