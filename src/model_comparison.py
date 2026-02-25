import pandas as pd

data = {
    "Model": [
        "MLP (Fully Connected Network)",
        "CNN + BiLSTM + Attention"
    ],
    "Accuracy (%)": [
        96.8,
        97.1
    ]
}

df = pd.DataFrame(data)
print(df)

print("\nConclusion:")
print("Deep temporal modeling improves performance.")
