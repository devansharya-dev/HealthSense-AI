import numpy as np
import pandas as pd
import tensorflow as tf

# Load ECG model
model = tf.keras.models.load_model(
    "D:/mini_project 2/src/backend/models/ecg_mitbih_final.h5"
)

def predict_ecg(file):
    try:
        # Read CSV
        df = pd.read_csv(file, header=None)

        # Take first row
        signal = df.iloc[0].values.astype("float32")

        # 🔥 FIX: handle MIT-BIH label column
        if signal.shape[0] == 188:
            signal = signal[:-1]  # drop label

        if signal.shape[0] != 187:
            return {
                "error": f"Invalid ECG length: {signal.shape[0]} (expected 187)"
            }

        # Reshape for model
        signal = signal.reshape(1, 187, 1)

        # Predict
        pred = model.predict(signal)
        class_id = int(np.argmax(pred))
        confidence = float(np.max(pred))

        return {
            "prediction": f"ECG Class {class_id}",
            "confidence": confidence
        }

    except Exception as e:
        return {"error": str(e)}
