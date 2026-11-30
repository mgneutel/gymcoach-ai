# GymCoach AI — PC Application

A **Streamlit** and **TensorFlow/Keras** application running on the host PC to manage the MQTT connection, evaluate exercise execution with computer vision models, track repetitions, and display user feedback and history.

## Features
- **Web Interface (Streamlit):** Navigation across **Home**, **Treino** (Workout), and **Progresso** (Progress) views, with a sidebar to configure the MQTT broker, check connection status, verify model availability, and reset progress.
- **MQTT Communication (`paho-mqtt`):** Subscribes to `AAIB/<topic>/preview` and `AAIB/<topic>/shot` (defaulting to base topic `PV` and broker `192.168.1.98`), and publishes command `"a"` to `AAIB/<topic>/cmd` to trigger a capture.
- **CNN Classification (`.keras`):**
  - **Bíceps curl (`bicep_curl_4classes_cnn.keras`):** Evaluates `150x150` grayscale inputs across `correta`, `curta`, `demasiado`, and `sem_curl` (using a `threshold_curl = 0.55` rule to detect curl presence).
  - **Agachamento (`squat_2classes_cnn.keras`):** Evaluates `150x150` grayscale inputs across `bem_feito` and `mal_feito`.
- **Session Tracking:** Sets a repetition target (`5` to `50`), counts repetitions and correct executions (`1 evaluation = 1 rep`), shows a confidence indicator, provides visual feedback, and stores the last `10` evaluations in history.

## How to Run
1. Make sure `bicep_curl_4classes_cnn.keras` and `squat_2classes_cnn.keras` are placed inside `models/` (or update `MODELS_DIR` in the script to match their path).
2. Ensure the required Python packages are installed in your environment (`streamlit`, `paho-mqtt`, `numpy`, `opencv-python`, `tensorflow`).
3. Start the app:
   ```bash
   streamlit run GymCoach_PC_centrado2.py
