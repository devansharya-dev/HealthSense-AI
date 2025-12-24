import tensorflow as tf
import numpy as np
import os

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "heart_disease_model_tf.h5")
MODEL_PATH = os.path.abspath(MODEL_PATH)

model = tf.keras.models.load_model(MODEL_PATH)

# EXACT feature order (standard Heart Disease dataset)
FEATURE_ORDER = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal"
]

def predict_heart_disease(data):
    try:
        # Ensure all 13 features exist
        missing = [f for f in FEATURE_ORDER if f not in data]
        if missing:
            return {"error": f"Missing features: {missing}"}

        # Build input vector in correct order
        x = np.array([float(data[f]) for f in FEATURE_ORDER]).reshape(1, -1)

        pred = model.predict(x)[0][0]

        return {
            "probability": float(pred),
            "result": "Heart Disease" if pred > 0.5 else "Healthy"
        }

    except Exception as e:
        return {"error": str(e)}
