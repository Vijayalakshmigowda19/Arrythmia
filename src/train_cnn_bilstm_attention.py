import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split

# ======================
# Load preprocessed data
# ======================
X = np.load("data/processed/beats.npy")   # (N, 200)
y = np.load("data/processed/labels.npy")  # (N,)

print("X shape:", X.shape)
print("y shape:", y.shape)

# Add channel dimension for CNN
X = X[:, None, :]  # (N, 1, 200)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)
X_test  = torch.tensor(X_test, dtype=torch.float32)
y_test  = torch.tensor(y_test, dtype=torch.long)

train_loader = DataLoader(
    TensorDataset(X_train, y_train),
    batch_size=256,   # faster
    shuffle=True
)

test_loader = DataLoader(
    TensorDataset(X_test, y_test),
    batch_size=256
)

# ======================
# Attention Layer
# ======================
class Attention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.attn = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        # x: (batch, time, hidden)
        weights = torch.softmax(self.attn(x), dim=1)
        context = (weights * x).sum(dim=1)
        return context

# ======================
# CNN + BiLSTM + Attention
# ======================
class CNN_BiLSTM_Attention(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2)
        )

        self.lstm = nn.LSTM(
            input_size=64,
            hidden_size=64,
            batch_first=True,
            bidirectional=True
        )

        self.attention = Attention(128)
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.cnn(x)               # (B, 64, 50)
        x = x.permute(0, 2, 1)        # (B, 50, 64)
        lstm_out, _ = self.lstm(x)    # (B, 50, 128)
        context = self.attention(lstm_out)
        return self.fc(context)

# ======================
# Training
# ======================
device = "cuda" if torch.cuda.is_available() else "cpu"
model = CNN_BiLSTM_Attention().to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

print("Starting training...")

EPOCHS = 4   # 🔥 FAST TRAINING

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)

        optimizer.zero_grad()
        preds = model(xb)
        loss = criterion(preds, yb)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch [{epoch+1}/{EPOCHS}] - Loss: {total_loss/len(train_loader):.4f}")

# ======================
# Evaluation
# ======================
model.eval()
correct = 0
total = 0

with torch.no_grad():
    for xb, yb in test_loader:
        xb, yb = xb.to(device), yb.to(device)
        preds = model(xb)
        correct += (preds.argmax(1) == yb).sum().item()
        total += yb.size(0)

print("Test Accuracy:", correct / total)

# ======================
# Save model
# ======================
import os
os.makedirs("outputs", exist_ok=True)

torch.save(model.state_dict(), "outputs/cnn_bilstm_attention.pth")
print("Model saved to outputs/cnn_bilstm_attention.pth")
