import os
import wfdb

# ✅ correct dataset path
DATA_PATH = "data/mitbih/mit-bih-arrhythmia-database-1.0.0"

# get all record names
records = sorted(
    list(set([f.split(".")[0] for f in os.listdir(DATA_PATH) if f.endswith(".hea")]))
)

print(f"Found records: {records[:5]} ... total: {len(records)}")

# read first record to verify
record = wfdb.rdrecord(os.path.join(DATA_PATH, records[0]))

print("Signal shape:", record.p_signal.shape)
print("Sampling frequency:", record.fs)
