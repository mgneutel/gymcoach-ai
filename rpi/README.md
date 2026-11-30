# GymCoach AI — Raspberry Pi Camera Node

Python image acquisition and preprocessing module (`rpi.py`) running on the **Raspberry Pi**, responsible for streaming camera previews and sending inference-ready captures over **MQTT**.

## Behavior
- **Continuous Preview:** Captures frames with `cv2.VideoCapture(0)` and publishes JPEG/Base64/JSON-encoded color images to `AAIB/<topic>/preview` (~5 FPS).
- **On-Demand Capture:** Subscribes to `AAIB/<topic>/cmd`; upon receiving `"a"`, grabs a fresh frame, resizes it to `150x150`, converts it to grayscale (`cv2.COLOR_BGR2GRAY`), saves a local copy for debugging, and publishes the image to `AAIB/<topic>/shot`.

## How to Run
1. Activate the isolated virtual environment (`venv`) on the Raspberry Pi (avoiding system package/PEP 668 conflicts and keeping compatible versions of `numpy`, `opencv-python`, and `paho-mqtt`).
2. Check the broker address (`BROKER`) and local output directory (`OUTPUT_DIR`) in `rpi.py`.
3. Run the script and enter the base topic when prompted (for example, `PV`):
   ```bash
   python3 rpi.py
