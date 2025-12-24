# src/training/train_image_tf.py

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models
import os

# -------------------------------
#  GPU CHECK
# -------------------------------
print("TensorFlow version:", tf.__version__)
print("GPUs available:", tf.config.list_physical_devices('GPU'))

# -------------------------------
#  PATHS
# -------------------------------
BASE_DIR = "data/chest_xray/"
TRAIN_DIR = os.path.join(BASE_DIR, "train")
VAL_DIR = os.path.join(BASE_DIR, "val")
TEST_DIR = os.path.join(BASE_DIR, "test")

# -------------------------------
#  IMAGE GENERATORS
# -------------------------------
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True
)
test_datagen = ImageDataGenerator(rescale=1./255)

train_gen = train_datagen.flow_from_directory(
    TRAIN_DIR, target_size=(224, 224), batch_size=32, class_mode='binary'
)
val_gen = test_datagen.flow_from_directory(
    VAL_DIR, target_size=(224, 224), batch_size=32, class_mode='binary'
)
test_gen = test_datagen.flow_from_directory(
    TEST_DIR, target_size=(224, 224), batch_size=32, class_mode='binary'
)

# -------------------------------
#  CNN MODEL
# -------------------------------
model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(224, 224, 3)),
    layers.MaxPooling2D(2,2),
    
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),
    
    layers.Conv2D(128, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),
    
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(1, activation='sigmoid')
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.summary()

# -------------------------------
#  TRAINING
# -------------------------------
history = model.fit(
    train_gen,
    epochs=100,
    validation_data=val_gen,
    verbose=1
)

# -------------------------------
# EVALUATION
# -------------------------------
test_loss, test_acc = model.evaluate(test_gen, verbose=1)
print(f"\n Test Accuracy: {test_acc*100:.2f}%")

# -------------------------------
#  SAVE MODEL
# -------------------------------
os.makedirs("models", exist_ok=True)
model.save("models/pneumonia_cnn_tf.h5")
print(" Model saved as models/pneumonia_cnn_tf.h5")

# -------------------------------
#  PLOT RESULTS (optional)
# -------------------------------
import matplotlib.pyplot as plt
plt.figure(figsize=(8,5))
plt.plot(history.history['accuracy'], label='Train Acc')
plt.plot(history.history['val_accuracy'], label='Val Acc')
plt.legend()
plt.title("Training vs Validation Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.show()
 