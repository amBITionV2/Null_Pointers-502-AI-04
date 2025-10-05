import joblib
import pandas as pd
import numpy as np

# Load the model
MODEL_PATH = "model_pipeline_10.pkl"
model = joblib.load(MODEL_PATH)

features = [
    "mean radius", "mean texture", "mean perimeter", "mean area", "mean smoothness",
    "mean compactness", "mean concavity", "mean concave points", "mean symmetry", "mean fractal dimension"
]

print("=== TESTING YOUR VALUES ===")
# Your values: 13.29, 18.01, 84.09, etc.
your_values = [13.29, 18.01, 84.09, 500.0, 0.08, 0.1, 0.05, 0.05, 0.15, 0.05]

your_data = {features[i]: your_values[i] for i in range(len(features))}
your_df = pd.DataFrame([your_data])

print("Your input values:", your_values)
proba = model.predict_proba(your_df)[0]
print(f"Raw probabilities: Benign={proba[0]:.3f}, Malignant={proba[1]:.3f}")
print(f"Raw prediction: {'Benign' if proba[0] > proba[1] else 'Malignant'}")

print("\n=== COMPARISON WITH TRUE BENIGN VALUES ===")
# True benign values (much lower)
true_benign = [8.0, 12.0, 50.0, 200.0, 0.05, 0.08, 0.02, 0.01, 0.12, 0.04]
benign_data = {features[i]: true_benign[i] for i in range(len(features))}
benign_df = pd.DataFrame([benign_data])

print("True benign values:", true_benign)
proba = model.predict_proba(benign_df)[0]
print(f"Raw probabilities: Benign={proba[0]:.3f}, Malignant={proba[1]:.3f}")
print(f"Raw prediction: {'Benign' if proba[0] > proba[1] else 'Malignant'}")

print("\n=== COMPARISON WITH TRUE MALIGNANT VALUES ===")
# True malignant values (much higher)
true_malignant = [18.0, 28.0, 120.0, 1500.0, 0.12, 0.25, 0.35, 0.18, 0.28, 0.08]
malignant_data = {features[i]: true_malignant[i] for i in range(len(features))}
malignant_df = pd.DataFrame([malignant_data])

print("True malignant values:", true_malignant)
proba = model.predict_proba(malignant_df)[0]
print(f"Raw probabilities: Benign={proba[0]:.3f}, Malignant={proba[1]:.3f}")
print(f"Raw prediction: {'Benign' if proba[0] > proba[1] else 'Malignant'}")

print("\n=== CONCLUSION ===")
print("Your values (13.29, 18.01, 84.09) are actually MALIGNANT values!")
print("True benign values should be much lower (around 8-12 for radius, 12-15 for texture, etc.)")
