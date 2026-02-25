import numpy as np
import torch
import matplotlib.pyplot as plt
from train_cnn_bilstm_attention import CNNBiLSTMAttention

# Load data
X = np.load("data/processed/beats.npy")
y = np.load("data/processed/labels.npy")

# Pick one sample
idx = 100
beat = X[idx]
true_label = y[idx]

# Load model
model = CNNBiLSTMAttention()
model.load_state_dict(torch.load("outputs/cnn_bilstm_attention.pth", weights_only=True))
model.eval()

# Predict
with torch.no_grad():
    x = torch.tensor(beat, dtype=torch.float32).unsqueeze(0).unsqueeze(1)
    output = model(x)
    pred_label = torch.argmax(output, dim=1).item()

# Plot
plt.figure(figsize=(10, 4))
plt.plot(beat, linewidth=2)
plt.title(f"ECG Beat | True Label: {true_label} | Predicted Label: {pred_label}")
plt.xlabel("Time")
plt.ylabel("Amplitude")
plt.grid(True)
plt.tight_layout()
plt.show()
