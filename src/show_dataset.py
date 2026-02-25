import numpy as np
import matplotlib.pyplot as plt
from collections import Counter

# -----------------------
# Load processed dataset
# -----------------------
X = np.load("data/processed/beats.npy")
y = np.load("data/processed/labels.npy")

print("Dataset shape:", X.shape)
print("Labels shape:", y.shape)

# -----------------------
# Class names
# -----------------------
class_map = {
    0: "Normal Beat",
    1: "SVEB",
    2: "PVC",
    3: "Fusion Beat",
    4: "Paced Beat"
}

# -----------------------
# 1️⃣ Show sample ECG beats (one from each class)
# -----------------------
plt.figure(figsize=(12, 8))

plot_index = 1
for cls in range(5):
    idx = np.where(y == cls)[0][0]
    plt.subplot(3, 2, plot_index)
    plt.plot(X[idx], color="black")
    plt.title(f"Class {cls}: {class_map[cls]}")
    plt.xlabel("Time")
    plt.ylabel("Amplitude")
    plot_index += 1

plt.tight_layout()
plt.show()

# -----------------------
# 2️⃣ Show class distribution
# -----------------------
counts = Counter(y)
labels = [class_map[k] for k in counts.keys()]
values = counts.values()

plt.figure(figsize=(8, 5))
plt.bar(labels, values)
plt.title("MIT-BIH Arrhythmia Class Distribution")
plt.ylabel("Number of Beats")
plt.xticks(rotation=20)
plt.tight_layout()
plt.show()

# -----------------------
# 3️⃣ Show random ECG beats
# -----------------------
plt.figure(figsize=(12, 6))
for i in range(6):
    idx = np.random.randint(0, len(X))
    plt.subplot(2, 3, i + 1)
    plt.plot(X[idx], color="blue")
    plt.title(class_map[y[idx]])
    plt.axis("off")

plt.suptitle("Random ECG Beat Samples", fontsize=14)
plt.tight_layout()
plt.show()

# ============================================================
# 4️⃣ RAW MIT-BIH DATASET STRUCTURE VISUALIZATION (.hea .dat .atr)
# ============================================================

import wfdb
import os

RAW_DATA_PATH = "data/mitbih/mit-bih-arrhythmia-database-1.0.0"

# Pick one record (100 is standard)
record_name = "100"
record_path = os.path.join(RAW_DATA_PATH, record_name)

# Load raw signal (.dat + .hea)
record = wfdb.rdrecord(record_path)

# Load annotations (.atr)
annotation = wfdb.rdann(record_path, "atr")

signal = record.p_signal[:, 0]  # ECG lead
fs = record.fs

# -----------------------
# Plot raw ECG signal
# -----------------------
plt.figure(figsize=(12, 4))
plt.plot(signal[:3000], color="black")  # first few seconds
plt.title("Raw ECG Signal from MIT-BIH (.dat + .hea)")
plt.xlabel("Samples")
plt.ylabel("Amplitude (mV)")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# -----------------------
# Plot annotations over ECG
# -----------------------
plt.figure(figsize=(12, 4))
plt.plot(signal[:3000], color="black", label="ECG Signal")

ann_samples = annotation.sample
ann_symbols = annotation.symbol

for s, sym in zip(ann_samples, ann_symbols):
    if s < 3000:
        plt.axvline(s, color="red", alpha=0.3)

plt.title("ECG Signal with Annotations (.atr)")
plt.xlabel("Samples")
plt.ylabel("Amplitude (mV)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

print("\nRAW FILE EXPLANATION:")
print(".hea → Header file (sampling rate, leads, metadata)")
print(".dat → Raw ECG waveform signal")
print(".atr → Beat annotations (Normal, PVC, etc.)")

