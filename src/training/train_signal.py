# src/training/train_signal.py
import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from sklearn.preprocessing import StandardScaler
from sklearn.utils import resample, class_weight
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# -------------------------------
# PATHS — correct ones for your setup
# -------------------------------
TRAIN_PATH = r"D:\mini_project 2\data\ECG\mitbih_train.csv"
TEST_PATH  = r"D:\mini_project 2\data\ECG\mitbih_test.csv"
SAVE_DIR   = "models"
os.makedirs(SAVE_DIR, exist_ok=True)

print("TensorFlow version:", tf.__version__)
print("GPUs available:", tf.config.list_physical_devices('GPU'))

# -------------------------------
# LOAD DATA
# -------------------------------
train_df = pd.read_csv(TRAIN_PATH, header=None)
test_df  = pd.read_csv(TEST_PATH,  header=None)

print(f"Loaded -> Train: {train_df.shape}, Test: {test_df.shape}")

# last column is label (0..4), other cols are signal samples
X_train_orig = train_df.iloc[:, :-1]
y_train_orig = train_df.iloc[:, -1].astype(int)
X_test = test_df.iloc[:, :-1].values
y_test = test_df.iloc[:, -1].astype(int).values

# -------------------------------
# BALANCE TRAINING SET BY DOWN-SAMPLING
# (KEEPING ALL DATA — if you want, remove this part to keep full data)
# -------------------------------
print("\nBalancing training set by downsampling to smallest class size...")
train_full = pd.concat([X_train_orig, y_train_orig.rename("label")], axis=1)

classes = sorted(train_full["label"].unique())
counts = train_full["label"].value_counts().sort_index()
print("Before balancing counts:", counts.to_dict())

min_count = counts.min()
balanced_parts = []
for c in classes:
    part = train_full[train_full["label"] == c]
    if len(part) > min_count:
        part = resample(part, replace=False, n_samples=min_count, random_state=42)
    balanced_parts.append(part)
balanced_train = pd.concat(balanced_parts).sample(frac=1, random_state=42).reset_index(drop=True)

X_train = balanced_train.iloc[:, :-1].values
y_train = balanced_train.iloc[:, -1].astype(int).values

print("After balancing counts:", np.bincount(y_train))

# -------------------------------
# SCALE / RESHAPE
# -------------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

# expand dims for Conv1D input: (samples, timesteps, channels)
X_train = np.expand_dims(X_train, axis=2)
X_test  = np.expand_dims(X_test, axis=2)

print(f"\nFinal shapes -> X_train: {X_train.shape}, y_train: {y_train.shape}, X_test: {X_test.shape}")

# -------------------------------
# MANUAL TRAIN-VALIDATION SPLIT (STRATIFIED)
# -------------------------------
X_train_split, X_val, y_train_split, y_val = train_test_split(
    X_train, y_train, test_size=0.2, stratify=y_train, random_state=42
)
print(f"Train split shape: {X_train_split.shape}, Validation shape: {X_val.shape}")

# -------------------------------
# CLASS WEIGHTS
# -------------------------------
cw = class_weight.compute_class_weight('balanced', classes=np.unique(y_train_split), y=y_train_split)
class_weights = dict(enumerate(cw))
print("Class weights:", class_weights)

# -------------------------------
# MODEL (Conv1D -> BatchNorm -> Pool -> Conv1D -> BatchNorm -> Pool -> LSTM -> Dense)
# with L2 regularization and increased dropout
# -------------------------------
num_classes = len(np.unique(y_train))

from tensorflow.keras import regularizers

model = models.Sequential([
    layers.Conv1D(128, 5, padding='same', activation='relu', kernel_regularizer=regularizers.l2(1e-4), input_shape=(X_train.shape[1], 1)),
    layers.BatchNormalization(),
    layers.MaxPooling1D(2),

    layers.Conv1D(256, 3, padding='same', activation='relu', kernel_regularizer=regularizers.l2(1e-4)),
    layers.BatchNormalization(),
    layers.MaxPooling1D(2),

    layers.Bidirectional(layers.LSTM(128, kernel_regularizer=regularizers.l2(1e-4))),

    layers.Dense(128, activation='relu', kernel_regularizer=regularizers.l2(1e-4)),
    layers.Dropout(0.5),
    layers.Dense(num_classes, activation='softmax')
])


optimizer = tf.keras.optimizers.Adam(learning_rate=1e-4)
model.compile(optimizer=optimizer, loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.summary()

# -------------------------------
# CALLBACKS
# -------------------------------
callbacks = [
    tf.keras.callbacks.ModelCheckpoint(f"{SAVE_DIR}/ecg_mitbih_best.h5", save_best_only=True, monitor='val_accuracy', mode='max'),
    tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, verbose=1)
]

# -------------------------------
# TRAIN
# -------------------------------
history = model.fit(
    X_train_split, y_train_split,
    validation_data=(X_val, y_val),
    epochs=100,
    batch_size=64,
    class_weight=class_weights,
    callbacks=callbacks,
    verbose=1
)

# -------------------------------
# EVALUATE ON TEST SET
# -------------------------------
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=1)
print(f"\nTest Accuracy: {test_acc * 100:.2f}%")

# -------------------------------
# SAVE FINAL MODEL
# -------------------------------
model.save(f"{SAVE_DIR}/ecg_mitbih_final.h5")
print(f"Model saved to {SAVE_DIR}/ecg_mitbih_final.h5")

# -------------------------------
# PLOT TRAINING HISTORY
# -------------------------------
plt.figure(figsize=(8,5))
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title("Training vs Validation Accuracy (MIT-BIH)")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.show()
