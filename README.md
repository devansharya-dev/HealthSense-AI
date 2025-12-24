# 🩺 HealthSense AI  
### An Intelligent Multi-Model Health Diagnosis System

HealthSense AI is an end-to-end AI-powered health diagnosis system that integrates multiple machine learning models with a Flask backend and a clean HTML/CSS frontend.  
The system provides real-time predictions for **Heart Disease**, **ECG abnormalities**, and **Pneumonia detection**.

This project demonstrates the practical deployment of AI/ML models in a real-world healthcare-oriented application.

---

## 🚀 Features

- 🫀 Heart Disease Prediction using clinical data  
- ⚡ ECG Analysis using MIT-BIH dataset (signal-based deep learning)  
- 🫁 Pneumonia Detection from Chest X-ray images  
- Flask-based REST APIs  
- Clean and responsive frontend  
- Confidence-based prediction output  

---

## 🧠 Models Used

| Module | Input Type | Output | Model Type |
|------|-----------|--------|------------|
| Heart Disease | Tabular data (JSON) | Risk / No Risk | ML Classifier |
| ECG (MIT-BIH) | CSV (187 signal values) | ECG Class | 1D Deep Learning |
| Pneumonia | Chest X-ray Image | Normal / Pneumonia | CNN |

---

## 🗂️ Project Structure

HealthSense-AI/
│
├── src/
│ └── backend/
│ ├── app.py
│ ├── routes/
│ │ ├── heart_routes.py
│ │ ├── ecg_routes.py
│ │ └── pneumonia_routes.py
│ ├── predictors/
│ │ ├── heart_predict.py
│ │ ├── ecg_predict.py
│ │ └── pneumonia_predict.py
│ └── models/
│ ├── heart_disease_model_tf.h5
│ ├── ecg_mitbih_final.h5
│ └── pneumonia_cnn_tf.h5
│
├── data/
│ ├── ECG/
│ ├── chest_xray/
│ └── tabular/
│
├── frontend/
│ ├── index.html
│ ├── style.css
│ └── script.js
│
└── README.md




🧪 How to Test
🫀 Heart Disease

Enter clinical values in the form

Click Predict

System returns heart disease risk prediction

⚡ ECG

Upload a CSV file containing 187 ECG signal values

System returns ECG class and confidence score

🫁 Pneumonia

Upload a chest X-ray image (.jpg or .png)

System returns Normal / Pneumonia with confidence

⚠️ Disclaimer

This project is intended for educational and research purposes only.
It is not a medical diagnostic tool and should not be used for real clinical decisions.



