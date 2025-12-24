import pandas as pd
import numpy as np
from tensorflow.keras.preprocessing import image

def preprocess_heart(file_path):
    df = pd.read_csv(file_path)
    return df.values

def preprocess_ecg(file_path):
    df = pd.read_csv(file_path)
    X = df.iloc[:, :-1].values
    return np.expand_dims(X, axis=2)

def preprocess_pneumonia(image_file):
    img = image.load_img(image_file, target_size=(224, 224))
    img_array = image.img_to_array(img) / 255.0
    return np.expand_dims(img_array, axis=0)
