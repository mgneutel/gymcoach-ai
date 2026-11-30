# GymCoach AI — CNN Models

Convolutional Neural Network (CNN) models trained with **TensorFlow/Keras** and used by the Streamlit PC application (`pc/GymCoach_PC_centrado2.py`) to classify exercise execution from `150x150` grayscale images.

## Models in This Directory
- **`bicep_curl_4classes_cnn.keras`:** Multi-class CNN for **Bíceps curl** (`correta`, `curta`, `demasiado`, and `sem_curl`), using a 4-unit softmax output, categorical cross-entropy loss, and an extra threshold rule (`threshold_curl = 0.55`) during evaluation.
- **`squat_2classes_cnn.keras`:** CNN for **Agachamento** (`bem_feito` and `mal_feito`) evaluated on `150x150` grayscale frames.

## Input & Training Notes
- **Expected Input Shape:** `150x150` pixels in grayscale (`0–255` scaled to `0.0–1.0` before inference).
- **Training & Validation:** Trained with TensorFlow/Keras and the Adam optimizer, using data augmentation (rotations and slight scale variations), class weights (for bicep curl class imbalance), and early stopping on manually split train/validation sets (30 validation samples per class).
- **Generalization Caveat:** Validation accuracy/loss curves and confusion matrices in the final report show strong performance on the captured dataset, which is sensitive to camera angle, framing, distance, and lighting conditions.

## External Downloads (Google Drive)
Because the trained model and weight files exceed GitHub's direct browser upload limit, they are hosted on Google Drive:
- **Drive folder:** [Open Google Drive folder](https://drive.google.com/drive/folders/1nhew1YUwfZcjlRRenv-QZuCGe3-GK9f1?usp=drive_link)
- **Expected files:** `bicep_curl_4classes_cnn.keras`, `squat_2classes_cnn.keras` (and optional `.h5` / weights files)

To run `pc/GymCoach_PC_centrado2.py` locally, download the `.keras` files and place them inside `pc/models/` (matching `MODELS_DIR` in the script).
