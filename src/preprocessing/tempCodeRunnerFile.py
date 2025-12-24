import pandas as pd
import numpy as np
import os

# -----------------------------
# Paths
# -----------------------------
INPUT_PATH = r"data/signals/ecg/merged/cleaned_signals.csv"
OUTPUT_PATH = r"data/signals/ecg/merged/balanced_signals.csv"

os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

# -----------------------------
# Load the existing ECG data
# -----------------------------
df = pd.read_csv(INPUT_PATH, header=0)
print("Loaded ECG data:", df.shape)

# Rename columns for clarity
df.columns = ["signal", "label"]

# -----------------------------
# Create synthetic 'abnormal' ECG data (label 1)
# -----------------------------
# Copy data and add small random noise
df_abnormal = df.copy()
df_abnormal["signal"] = df_abnormal["signal"] + np.random.normal(0, 0.05, len(df_abnormal))
df_abnormal["label"] = 1  # new class

# -----------------------------
# Combine both (balanced dataset)
# -----------------------------
df_combined = pd.concat([df, df_abnormal], ignore_index=True)
df_combined = df_combined.sample(frac=1, random_state=42).reset_index(drop=True)  # shuffle

# -----------------------------
# Save final dataset
# -----------------------------
df_combined.to_csv(OUTPUT_PATH, index=False)
print("Balanced dataset saved at:", OUTPUT_PATH)
print(df_combined["label"].value_counts())
