# src/preprocessing/signal_preprocess.py

import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# -------------------------------
# PATH SETUP
# -------------------------------
RAW_DIR = "data/signals/ecg/cleaned"
CLEAN_PATH = "data/signals/ecg/merged/cleaned_signals.csv"
SPLIT_DIR = "data/signals/ecg/splits"

os.makedirs(os.path.dirname(CLEAN_PATH), exist_ok=True)
os.makedirs(SPLIT_DIR, exist_ok=True)

# -------------------------------
# 1️⃣ COMBINE ALL CSV FILES
# -------------------------------
all_files = [f for f in os.listdir(RAW_DIR) if f.endswith(".csv")]
data_list = []

for file in all_files:
    file_path = os.path.join(RAW_DIR, file)
    try:
        df = pd.read_csv(file_path, header=None)
        # Clean non-numeric data (if some columns have strings)
        df = df.apply(pd.to_numeric, errors="coerce")
        df.dropna(axis=1, how="all", inplace=True)
        df.fillna(method='ffill', inplace=True)
        df.fillna(method='bfill', inplace=True)

        # If file has a target label encoded in its name (e.g., normal_1.csv / abnormal_2.csv)
        if "normal" in file.lower():
            label = 0
        elif "abnormal" in file.lower() or "arr" in file.lower():
            label = 1
        else:
            label = 0  # Default (can update later)

        df["label"] = label
        data_list.append(df)

    except Exception as e:
        print(f"Skipped {file} due to error: {e}")

# Combine all signals
combined_df = pd.concat(data_list, ignore_index=True)
print(f"Combined {len(all_files)} files into shape: {combined_df.shape}")

# -------------------------------
# 2️⃣ CLEANING
# -------------------------------
# Replace missing or inf values
combined_df.replace([np.inf, -np.inf], np.nan, inplace=True)
combined_df.fillna(combined_df.mean(), inplace=True)

# Separate features and labels
X = combined_df.drop("label", axis=1)
y = combined_df["label"]

# -------------------------------
# 3️⃣ SCALING
# -------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=X.columns)

# Combine scaled data + label
cleaned_df = pd.concat([X_scaled, y.reset_index(drop=True)], axis=1)

# Save cleaned combined file
cleaned_df.to_csv(CLEAN_PATH, index=False)
print(f"Cleaned data saved to: {CLEAN_PATH}")

# -------------------------------
# 4️⃣ TRAIN/VAL/TEST SPLIT
# -------------------------------
X_train, X_temp, y_train, y_temp = train_test_split(
    X_scaled, y, test_size=0.3, stratify=y, random_state=42
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42
)

# Save splits
train = pd.concat([X_train, y_train], axis=1)
val = pd.concat([X_val, y_val], axis=1)
test = pd.concat([X_test, y_test], axis=1)

train.to_csv(f"{SPLIT_DIR}/train.csv", index=False)
val.to_csv(f"{SPLIT_DIR}/val.csv", index=False)
test.to_csv(f"{SPLIT_DIR}/test.csv", index=False)

print(f"Data splits saved successfully:")
print(f"Train: {train.shape}, Val: {val.shape}, Test: {test.shape}")
print("ECG signal preprocessing completed successfully!")
