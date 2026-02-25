import os
import wfdb
import matplotlib.pyplot as plt

# -----------------------------------
# Dataset path
# -----------------------------------
DATASET_PATH = "data/mitbih/mit-bih-arrhythmia-database-1.0.0"
RECORD = "100"

# -----------------------------------
# 1️⃣ Show dataset file structure
# -----------------------------------
print("\nDATASET FILE STRUCTURE (Sample Records):\n")

files = sorted(os.listdir(DATASET_PATH))
for f in files[:15]:
    print(f)

print("\nEach record consists of:")
print(".hea → Header file (metadata)")
print(".dat → Raw ECG signal")
print(".atr → Annotations (beat labels)\n")

# -----------------------------------
# 2️⃣ Load header + signal
# -----------------------------------
record = wfdb.rdrecord(os.path.join(DATASET_PATH, RECORD))

print("HEADER INFORMATION (.hea):")
print("Sampling Frequency:", record.fs)
print("Number of Leads:", record.n_sig)
print("Signal Length:", record.sig_len)

# -----------------------------------
# 3️⃣ Plot raw ECG signal (.dat)
# -----------------------------------
signal = record.p_signal[:, 0]

plt.figure(figsize=(12, 4))
plt.plot(signal[:3000], color="black")
plt.title("Raw ECG Signal (.dat) – Not Image, Not Table")
plt.xlabel("Sample Index")
plt.ylabel("Amplitude (mV)")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# -----------------------------------
# 4️⃣ Load annotations (.atr)
# -----------------------------------
annotation = wfdb.rdann(os.path.join(DATASET_PATH, RECORD), "atr")

print("\nANNOTATION SAMPLE (.atr):")
for i in range(10):
    print(f"Sample: {annotation.sample[i]}, Label: {annotation.symbol[i]}")

# -----------------------------------
# 5️⃣ ECG + annotation visualization
# -----------------------------------
plt.figure(figsize=(12, 4))
plt.plot(signal[:3000], color="black", label="ECG Signal")

for s in annotation.sample:
    if s < 3000:
        plt.axvline(s, color="red", alpha=0.2)

plt.title("ECG Signal with Beat Annotations (.atr)")
plt.xlabel("Sample Index")
plt.ylabel("Amplitude (mV)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
