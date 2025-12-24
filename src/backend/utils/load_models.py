from tensorflow.keras.models import load_model
import os

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../models"))

def load_all_models():
    heart_model = load_model(os.path.join(BASE_DIR, "heart_disease_model_tf.h5"))
    ecg_model = load_model(os.path.join(BASE_DIR, "ecg_mitbih_final.h5"))
    pneumonia_model = load_model(os.path.join(BASE_DIR, "pneumonia_cnn_tf.h5"))
    print("✅ All models loaded successfully.")
    return {
        "heart": heart_model,
        "ecg": ecg_model,
        "pneumonia": pneumonia_model
    }
