import wfdb
import matplotlib.pyplot as plt
import os

# Dataset path
DATA_PATH = "data/mitbih/mit-bih-arrhythmia-database-1.0.0"

# Choose multiple records
RECORDS = ["100", "101", "102", "103"]

plt.figure(figsize=(14, 10))

plot_index = 1

for record_id in RECORDS:

    # Read ECG record
    record = wfdb.rdrecord(os.path.join(DATA_PATH, record_id))
    annotation = wfdb.rdann(os.path.join(DATA_PATH, record_id), "atr")

    # Print dataset info
    print(f"\nRecord {record_id}")
    print("Signal shape:", record.p_signal.shape)
    print("Sampling frequency:", record.fs)
    print("Number of annotations:", len(annotation.sample))

    # Take first 10 seconds
    fs = record.fs
    samples_10_sec = fs * 10

    signal = record.p_signal[:samples_10_sec, 0]
    time = [i/fs for i in range(samples_10_sec)]

    # Plot
    plt.subplot(len(RECORDS), 1, plot_index)
    plt.plot(time, signal)
    plt.title(f"Record {record_id} - First 10 Seconds")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Amplitude (mV)")
    plt.grid(True)

    plot_index += 1

plt.tight_layout()
plt.show()
