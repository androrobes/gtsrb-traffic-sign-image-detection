# Traffic Sign Image Classification (GTSRB CNN + Streamlit App)

An end-to-end computer vision project that classifies **43 German traffic sign categories** using a custom Convolutional Neural Network (CNN) built in TensorFlow/Keras, deployed via an interactive Streamlit web application with production-style input validation and confidence thresholding.

---

## Project Highlights
* **Model Performance:** Achieved **99.33% test accuracy** across 43 traffic sign classes on the German Traffic Sign Recognition Benchmark (GTSRB) dataset.
* **Production-Minded Inference:** Implemented a **four-tier confidence thresholding system** to handle low-certainty predictions safely rather than blindly returning top-1 guesses.
* **Input Guardrails:** Added client-side file validation (format checks and a **20 MB file size cap**) to prevent runtime errors during image upload.

---

## Tech Stack
* **Deep Learning & ML:** Python, TensorFlow, Keras, Scikit-learn, NumPy, Pandas
* **Image Processing:** OpenCV / Pillow
* **Web Application:** Streamlit

---

## Model Architecture & Pipeline
1. **Preprocessing:** Resized input images to uniform dimensions, normalized pixel values (`[0, 1]`), and applied one-hot encoding across all 43 classes.
2. **CNN Architecture:** 4-layer Convolutional Neural Network incorporating convolutional feature extraction blocks, pooling layers, dropout regularization to prevent overfitting, and a softmax classification head.
3. **Evaluation:** Validated on a held-out test set using overall accuracy, per-class precision/recall, and confusion matrix error analysis.
---

## Demo Screenshots

### Threshold Sensitivity Settings
![Threshold Sensitivity Settings Demo](assets/demo00.png)

### Real-Time Prediction & Confidence Thresholding
![Traffic Sign Prediction Demo](assets/demo01.png)
![Traffic Sign Prediction Demo](assets/demo02.png)
![Traffic Sign Prediction Demo](assets/demo03.png)

### Input Validation
![Input Validation Demo](assets/validation_demo01.png)
![Input Validation Demo](assets/validation_demo02.png)
![Input Validation Demo](assets/validation_demo03.png)

### Low-Confidence Handling
![Low-Confidence Handling](assets/validation_demo04.png)

---

## Web App Repository Structure
```text
├── app.py                  # Streamlit web application for real-time inference
├── run_app.bat             # Windows quick-launch script
├── models/                 # Saved TensorFlow/Keras model weights (.h5 / .keras)
├── notebooks/              # Data exploration, model training, and evaluation notebooks
├── requirements.txt        # Python dependencies
└── README.md
