# src/evaluation/evaluate_models.py

import os
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report
from tensorflow.keras.models import load_model

# -------------------------------
# Model & Dataset Info
# -------------------------------
models_info = [
    {
        "name": "Heart Disease",
        "model_path": r"D:\mini_project 2\models\heart_disease_model_tf.h5",
        "data_type": "tabular",
        "test_path": r"D:\mini_project 2\data\tabular\heart\cleaned\heart_clean.csv"
    },
    {
        "name": "ECG (MIT-BIH)",
        "model_path": r"D:\mini_project 2\models\ecg_mitbih_final.h5",
        "data_type": "tabular",
        "test_path": r"D:\mini_project 2\data\ECG\mitbih_test.csv"
    },
    {
        "name": "Pneumonia",
        "model_path": r"D:\mini_project 2\models\pneumonia_cnn_tf.h5",
        "data_type": "image",
        "test_path": r"D:\mini_project 2\data\chest_xray\test"
    }
]

print("\n🚀 Starting Model Evaluation...\n")

# -------------------------------
# Helper: Evaluate Tabular Data
# -------------------------------
def evaluate_tabular(model, df):
    if "label" in df.columns:
        X = df.drop(columns=["label"])
        y = df["label"].values
    elif "target" in df.columns:
        X = df.drop(columns=["target"])
        y = df["target"].values
    else:
        X = df.iloc[:, :-1]
        y = df.iloc[:, -1]

    # For Conv1D models (ECG)
    if len(X.shape) == 2:
        X = np.expand_dims(X, axis=2)

    preds = model.predict(X, verbose=0)
    preds = np.argmax(preds, axis=1) if preds.shape[1] > 1 else (preds > 0.5).astype(int).flatten()

    print(classification_report(y, preds))
    return y, preds


# -------------------------------
# Main Evaluation Loop
# -------------------------------
for info in models_info:
    print(f"\n🔍 Evaluating Model: {info['name']}")
    print(f"📂 Model file: {info['model_path']}")

    if not os.path.exists(info["model_path"]):
        print(f"❌ Model file not found: {info['model_path']}")
        continue

    model = load_model(info["model_path"])
    print("✅ Model loaded successfully.\n")

    # Confirm model input shape
    print("🧠 Model input shape:", model.input_shape)

    # --- Tabular Data Evaluation ---
    if info["data_type"] == "tabular":
        if not os.path.exists(info["test_path"]):
            print(f"❌ Test file not found: {info['test_path']}")
            continue

        df = pd.read_csv(info["test_path"], header=None if "ECG" in info["name"] else 0)
        print(f"✅ Loaded test data: {df.shape}")
        evaluate_tabular(model, df)

    # --- Image Data Evaluation (Pneumonia) ---
    elif info["data_type"] == "image":
        if not os.path.exists(info["test_path"]):
            print(f"❌ Test directory not found: {info['test_path']}")
            continue

        # Adjust image size based on model input
        target_size = model.input_shape[1:3] if model.input_shape[1] is not None else (224, 224)

        datagen = tf.keras.preprocessing.image.ImageDataGenerator(rescale=1.0 / 255)
        test_gen = datagen.flow_from_directory(
            info["test_path"],
            target_size=target_size,
            color_mode='rgb',
            class_mode='binary',
            batch_size=32,
            shuffle=False
        )

        # Debug info
        batch = next(iter(test_gen))
        print("🖼️ Sample batch shape:", batch[0].shape)

        preds = (model.predict(test_gen, verbose=0) > 0.5).astype(int)
        y_true = test_gen.classes
        print(classification_report(y_true, preds))

print("\n✅ All Models Evaluated Successfully!")
