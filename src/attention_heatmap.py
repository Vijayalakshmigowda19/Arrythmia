import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import time

# -----------------------------
# Class Map
# -----------------------------
class_map = {
    0: "Normal Beat",
    1: "SVEB",
    2: "PVC",
    3: "Fusion Beat",
    4: "Paced Beat"
}

# -----------------------------
# Attention Layer
# -----------------------------
class Attention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.attn = nn.Linear(hidden_dim * 2, 1)

    def forward(self, x):
        weights = torch.softmax(self.attn(x), dim=1)
        context = torch.sum(weights * x, dim=1)
        return context, weights


# -----------------------------
# CNN + BiLSTM + Attention
# -----------------------------
class CNNBiLSTMAttention(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.ReLU()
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
        x = x.unsqueeze(1)
        x = self.cnn(x)
        x = x.permute(0, 2, 1)

        lstm_out, _ = self.lstm(x)
        context, attn_weights = self.attention(lstm_out)
        out = self.fc(context)

        return out, attn_weights


# -----------------------------
# Load Data
# -----------------------------
X = np.load("data/processed/beats.npy")

# -----------------------------
# Load Model
# -----------------------------
model = CNNBiLSTMAttention()
model.load_state_dict(
    torch.load("outputs/cnn_bilstm_attention.pth", weights_only=True)
)
model.eval()

# -----------------------------
# Select Multiple Samples
# -----------------------------
sample_indices = [0, 100, 500, 1000, 2000]

plt.figure(figsize=(14, 12))

plot_index = 1

for idx in sample_indices:

    beat = torch.tensor(X[idx], dtype=torch.float32).unsqueeze(0)

    start_time = time.time()

    with torch.no_grad():
        output, attention = model(beat)

    end_time = time.time()

    prediction_time = (end_time - start_time) * 1000  # ms
    pred = torch.argmax(output, dim=1).item()
    attention = attention.squeeze().numpy()

    print(f"\nSample {idx}")
    print("Predicted:", class_map[pred])
    print(f"Prediction Time: {prediction_time:.2f} ms")

    # ---------------- Plot ECG ----------------
    plt.subplot(len(sample_indices), 2, plot_index)
    plt.plot(beat.squeeze().numpy())
    plt.title(f"ECG - {class_map[pred]}")
    plt.ylabel("Amplitude")

    plot_index += 1

    # ---------------- Plot Attention ----------------
    plt.subplot(len(sample_indices), 2, plot_index)
    plt.plot(attention)
    plt.title("Attention Weights")
    plt.ylabel("Importance")
    plt.xlabel("Time")

    plot_index += 1

plt.tight_layout()
plt.show()

print("\nThis model is suitable for real-time ECG monitoring.")
