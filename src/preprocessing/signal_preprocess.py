import wfdb
import pandas as pd
import numpy as np
import os

RAW_DIR = RAW_DIR = "data/mit-bih-arrhythmia-database-1.0.0/"

CLEAN_DIR = "data/signals/ecg/cleaned/"
os.makedirs(CLEAN_DIR, exist_ok=True)

# Find all record names (without extension)
records = [f.split('.')[0] for f in os.listdir(RAW_DIR) if f.endswith('.dat')]

for rec in records:
    record_path = os.path.join(RAW_DIR, rec)
    try:
        record = wfdb.rdrecord(record_path)
        signal = record.p_signal[:, 0]  # use first ECG channel
        signal = signal / np.max(np.abs(signal))  # normalize between -1 and 1

        df = pd.DataFrame(signal, columns=['ECG'])
        save_path = os.path.join(CLEAN_DIR, f"{rec}.csv")
        df.to_csv(save_path, index=False)
        print(f" Saved cleaned signal: {save_path}")
    except Exception as e:
        print(f" Error processing {rec}: {e}")

print("All ECG signals preprocessed successfully!")
