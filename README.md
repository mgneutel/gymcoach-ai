# GymCoach AI

Real-time exercise classification system with a Streamlit user interface and MQTT communication, developed for the **Aplicações Avançadas de Instrumentação Biomédica** course at **NOVA School of Science & Technology** (2025/26) by **Ana Lúcia Neves (70675)** and **Maria Neutel (70616)**.

## Overview
**GymCoach AI** supports real-time exercise classification and feedback for **Bíceps curl** (`correta`, `curta`, `demasiado`, `sem_curl`) and **Agachamento** (`bem_feito`, `mal_feito`), using `150x150` grayscale frames, Convolutional Neural Networks (CNNs) trained with TensorFlow/Keras, and MQTT messaging (`AAIB/<topic>/cmd`, `AAIB/<topic>/preview`, `AAIB/<topic>/shot`, and prediction topics).

## Repository Structure
- **`pc/`:** Streamlit PC application (`GymCoach_PC_centrado2.py`), `home_exercise.png`, CNN training notebooks (`model_train_bicep_curl.ipynb`, `model_train_squat.ipynb`), `models/` documentation, and `pc/README.md`.
- **`rpi/`:** Raspberry Pi camera capture and MQTT integration script (`rpi.py` / `rpi2_comentado.py`).
- **`docs/`:** Final project report (`Relatório_Projeto_final_AAIB_70675_70616.pdf`) and documentation notes (`docs/README.md`).

## External Files (Google Drive)
Large trained model/weight files (`.keras` and `.h5`) and the image dataset (`ImgDataset/`) exceed GitHub's direct browser upload limit and are hosted on Google Drive:
- **Drive folder:** [Open Google Drive folder](https://drive.google.com/drive/folders/1nhew1YUwfZcjlRRenv-QZuCGe3-GK9f1?usp=drive_link)
- **Local setup:** Download `bicep_curl_4classes_cnn.keras` and `squat_2classes_cnn.keras` into `pc/models/` before running the Streamlit application.

## Documentation
See `docs/Relatório_Projeto_final_AAIB_70675_70616.pdf` (in Portuguese) and `docs/README.md` for full details on architecture, dataset acquisition, CNN training and validation, usage instructions, limitations, and future work.# gymcoach-ai
