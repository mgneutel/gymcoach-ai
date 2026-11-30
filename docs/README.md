# GymCoach AI — Documentation

Final technical documentation for the **GymCoach AI** real-time exercise classification project, developed for the **Aplicações Avançadas de Instrumentação Biomédica** course at **NOVA School of Science & Technology** (2025/26).

## Contents
- **`Relatório_Projeto_final_AAIB_70675_70616.pdf`:** Final project report *(written in Portuguese)*, it covers:
  - System motivation, theoretical background, and distributed architecture (Raspberry Pi + PC + MQTT).
  - Dataset acquisition (bicep curl and squat images captured with a webcam over MQTT) and manual train/validation splitting.
  - CNN training methodology (TensorFlow/Keras, data augmentation, class weights, early stopping, accuracy/loss curves, and validation confusion matrices).
  - Real-time usage instructions, Streamlit interface overview, usage examples, limitations, and future work.

## Note on Report vs. Current Scripts
The report describes the overall project architecture and model training/validation setup (including local/edge inference and the `AAIB/PV/...` MQTT topics), while the scripts in this repository (`rpi/rpi.py` and `pc/GymCoach_PC_centrado2.py`) implement the color preview stream (`AAIB/<topic>/preview`), `150x150` grayscale capture (`AAIB/<topic>/shot`) triggered by command `"a"` (`AAIB/<topic>/cmd`), and `.keras` model evaluation in the Streamlit application.
