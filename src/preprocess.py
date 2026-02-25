import wfdb
import numpy as np
import os
from glob import glob

DATASET_PATH = r"data/mitbih/mit-bih-arrhythmia-database-1.0.0"
SAVE_PATH = r"data/processed"

os.makedirs(SAVE_PATH, exist_ok=True)

beats = []
labels = []

# Map MIT-BIH symbols to classes
label_map = {
    'N': 0,  # Normal
    'L': 0,
    'R': 0,
    'A': 1,  # Atrial
    'V': 2,  # Ventricular
    'F': 3,  # Fusion
    '/': 4   # Paced
}

records = [os.path.basename(f).replace('.dat', '') 
           for f in glob(os.path.join(DATASET_PATH, "*.dat"))]

print("Total records:", len(records))

for rec in records:
    record = wfdb.rdrecord(os.path.join(DATASET_PATH, rec))
    ann = wfdb.rdann(os.path.join(DATASET_PATH, rec), 'atr')

    signal = record.p_signal[:, 0]

    for i, sym in enumerate(ann.symbol):
        if sym in label_map:
            idx = ann.sample[i]

            # Extract 200-sample window
            if idx - 100 > 0 and idx + 100 < len(signal):
                beat = signal[idx-100:idx+100]
                beats.append(beat)
                labels.append(label_map[sym])

beats = np.array(beats)
labels = np.array(labels)

np.save(os.path.join(SAVE_PATH, "beats.npy"), beats)
np.save(os.path.join(SAVE_PATH, "labels.npy"), labels)

print("Saved beats:", beats.shape)
print("Saved labels:", labels.shape)
