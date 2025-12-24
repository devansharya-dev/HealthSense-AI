import numpy as np
from PIL import Image
import tensorflow as tf

# load model once
model = tf.keras.models.load_model(
    "D:/mini_project 2/src/backend/models/pneumonia_cnn_tf.h5"
)

def predict_pneumonia(file):
    try:
        # 1. Read image from Flask file object
        img = Image.open(file).convert("RGB")

        # 2. Resize to model input size (CHANGE if needed)
        img = img.resize((224, 224))

        # 3. Convert to numpy
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        # 4. Predict
        pred = model.predict(img_array)[0][0]

        # 5. Result
        if pred > 0.5:
            return {"prediction": "Pneumonia Detected", "confidence": float(pred)}
        else:
            return {"prediction": "Normal", "confidence": float(1 - pred)}

    except Exception as e:
        return {"error": str(e)}
