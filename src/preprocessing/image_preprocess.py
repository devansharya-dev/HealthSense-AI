# src/preprocessing/image_preprocess.py

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os
import pickle

# -------------------------------
# PATH SETUP
# -------------------------------
BASE_DIR = "data/chest_xray"
TRAIN_DIR = os.path.join(BASE_DIR, "train")
VAL_DIR = os.path.join(BASE_DIR, "val")
TEST_DIR = os.path.join(BASE_DIR, "test")

# -------------------------------
# IMAGE GENERATORS
# -------------------------------
# Training generator with data augmentation
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True
)

# Validation and testing generators without augmentation
test_datagen = ImageDataGenerator(rescale=1./255)

# -------------------------------
# LOAD IMAGES FROM FOLDERS
# -------------------------------
train_gen = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(224, 224),
    batch_size=32,
    class_mode='binary'
)

val_gen = test_datagen.flow_from_directory(
    VAL_DIR,
    target_size=(224, 224),
    batch_size=32,
    class_mode='binary'
)

test_gen = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=(224, 224),
    batch_size=32,
    class_mode='binary'
)

# -------------------------------
# INFO OUTPUT
# -------------------------------
print("\nImage data generators are ready for TensorFlow training.\n")
print(f"Training samples: {train_gen.samples}")
print(f"Validation samples: {val_gen.samples}")
print(f"Testing samples: {test_gen.samples}")

# -------------------------------
# SAVE CLASS INDICES
# -------------------------------
PREPROCESSED_DIR = os.path.join(BASE_DIR, "preprocessed")
os.makedirs(PREPROCESSED_DIR, exist_ok=True)

with open(os.path.join(PREPROCESSED_DIR, "generators.pkl"), "wb") as f:
    pickle.dump({'class_indices': train_gen.class_indices}, f)

print(f"\nSaved class label mapping to: {os.path.join(PREPROCESSED_DIR, 'generators.pkl')}")
