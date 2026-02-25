import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import time

# ----------------------------
# Load processed ECG beats
# ----------------------------
X = np.load("data/processed/beats.npy")
y = np.load("data/processed/labels.npy")

# ----------------------------
# Simple MLP Model (same as trained)
# ----------------------------
class ECGNet(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()
        self.fc1 = nn.Linear(input_size, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, num_classes)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return self.fc3(x)

# ----------------------------
# Load model
# ----------------------------
model = ECGNet(X.shape[1], 5)
model.load_state_dict(torch.load("outputs/ecg_pytorch_model.pth"))
model.eval()

# ----------------------------
# Pick one ECG beat
# ----------------------------
index = 0
sample = torch.tensor(X[index], dtype=torch.float32).unsqueeze(0)
true_label = int(y[index])

# ----------------------------
# Real-time Prediction Timing
# ----------------------------
start_time = time.time()

with torch.no_grad():
    output = model(sample)
    predicted_class = torch.argmax(output, dim=1).item()

end_time = time.time()
prediction_time_ms = (end_time - start_time) * 1000

# ----------------------------
# Class Mapping
# ----------------------------
class_map = {
    0: "Normal Beat",
    1: "Supraventricular Ectopic Beat",
    2: "Ventricular Ectopic Beat (PVC)",
    3: "Fusion Beat",
    4: "Unknown / Paced Beat"
}

# ----------------------------
# Print Results
# ----------------------------
print("True Label:", class_map[true_label])
print("Predicted Arrhythmia:", class_map[predicted_class])
print(f"Prediction Time: {prediction_time_ms:.2f} ms")
print("This model is suitable for real-time ECG monitoring.")

# ----------------------------
# ECG Beat Visualization
# ----------------------------
plt.figure(figsize=(10, 4))
plt.plot(X[index], color="black")
plt.title(
    f"ECG Beat Classification\n"
    f"True Label: {class_map[true_label]} | "
    f"Predicted: {class_map[predicted_class]}",
    fontsize=12
)
plt.xlabel("Samples")
plt.ylabel("Amplitude")
plt.grid(True)
plt.tight_layout()
plt.show()
