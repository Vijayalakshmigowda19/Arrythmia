import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import time

# -----------------------
# Load data
# -----------------------
X = np.load("data/processed/beats.npy")
y = np.load("data/processed/labels.npy")

# -----------------------
# Class mapping
# -----------------------
class_map = {
    0: "Normal Beat",
    1: "SVEB",
    2: "PVC",
    3: "Fusion Beat",
    4: "Paced Beat"
}

# -----------------------
# Attention Module
# -----------------------
class Attention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.attn = nn.Linear(hidden_dim * 2, 1)

    def forward(self, lstm_out):
        weights = torch.softmax(self.attn(lstm_out), dim=1)
        context = torch.sum(weights * lstm_out, dim=1)
        return context, weights


# -----------------------
# CNN + BiLSTM + Attention Model
# -----------------------
class CNNBiLSTMAttention(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )

        self.lstm = nn.LSTM(
            input_size=64,
            hidden_size=64,
            batch_first=True,
            bidirectional=True
        )

        self.attention = Attention(64)
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        x = x.unsqueeze(1)            # (B, 1, 200)
        x = self.cnn(x)               # (B, 64, 50)
        x = x.permute(0, 2, 1)        # (B, 50, 64)
        lstm_out, _ = self.lstm(x)    # (B, 50, 128)
        context, attn = self.attention(lstm_out)
        out = self.fc(context)
        return out, attn


# -----------------------
# Load trained model
# -----------------------
model = CNNBiLSTMAttention()
model.load_state_dict(
    torch.load("outputs/cnn_bilstm_attention.pth", map_location="cpu")
)
model.eval()

# -----------------------
# Select samples (FORCE all classes)
# -----------------------
sample_indices = []
for cls in range(5):
    idxs = np.where(y == cls)[0][:2]   # 2 samples per class
    sample_indices.extend(idxs)

# -----------------------
# Run inference + plots
# -----------------------
for idx in sample_indices:
    beat = torch.tensor(X[idx], dtype=torch.float32).unsqueeze(0)

    start = time.time()
    with torch.no_grad():
        output, attn = model(beat)
        pred = torch.argmax(output, dim=1).item()
    end = time.time()

    prediction_time_ms = (end - start) * 1000

    attn = attn.squeeze().numpy()
    signal = X[idx]

    plt.figure(figsize=(10, 4))
    plt.plot(signal, label="ECG Signal", color="black")
    plt.fill_between(
        range(len(attn)),
        np.min(signal),
        np.max(signal),
        alpha=attn / attn.max(),
        color="red",
        label="Attention"
    )

    plt.title(
        f"True: {class_map[y[idx]]} | Predicted: {class_map[pred]}\n"
        f"Prediction Time: {prediction_time_ms:.2f} ms"
    )
    plt.xlabel("Time")
    plt.ylabel("Amplitude")
    plt.legend()
    plt.tight_layout()
    plt.show()
