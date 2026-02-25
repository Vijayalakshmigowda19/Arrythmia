import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay

# Load processed data
X = np.load("data/processed/beats.npy")
y = np.load("data/processed/labels.npy")

# Define same model
class ECGNet(nn.Module):
    def __init__(self, input_size, num_classes):
        super(ECGNet, self).__init__()
        self.fc1 = nn.Linear(input_size, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, num_classes)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

input_size = X.shape[1]
num_classes = len(np.unique(y))

model = ECGNet(input_size, num_classes)
model.load_state_dict(torch.load("outputs/ecg_pytorch_model.pth"))
model.eval()

# Predict
with torch.no_grad():
    outputs = model(torch.tensor(X, dtype=torch.float32))
    _, preds = torch.max(outputs, 1)

y_true = y
y_pred = preds.numpy()

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot()
plt.title("MIT-BIH Confusion Matrix")
plt.show()

# Classification Report
print("\nClassification Report:\n")
print(classification_report(y_true, y_pred))

# Plot sample ECG beats
for i in range(3):
    plt.figure()
    plt.plot(X[i])
    plt.title(f"ECG Beat Example {i} - Class {y[i]}")
    plt.xlabel("Samples")
    plt.ylabel("Amplitude")
    plt.show()
