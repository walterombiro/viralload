import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

# Load model
with open('model.pkl', 'rb') as f:
    model_dict = pickle.load(f)

scaler = model_dict['scaler']
level1_model = model_dict['level1_model']
meta_model = model_dict['super_meta_model']

print("=" * 60)
print("DEBUGGING META MODEL PREDICTIONS")
print("=" * 60)

# Test with some sample level1 probabilities
print("\nTesting different level1 probability inputs:")
print("-" * 60)

test_cases = [
    ([0.99, 0.01], "99% suppressed, 1% unsuppressed"),
    ([0.01, 0.99], "1% suppressed, 99% unsuppressed"),
    ([0.50, 0.50], "50% suppressed, 50% unsuppressed"),
    ([0.75, 0.25], "75% suppressed, 25% unsuppressed"),
    ([0.25, 0.75], "25% suppressed, 75% unsuppressed"),
]

for probs, desc in test_cases:
    level1_input = np.array([probs])
    meta_output = meta_model.predict_proba(level1_input)
    meta_pred = meta_model.predict(level1_input)
    print(f"\nLevel1: {desc}")
    print(f"  Level1 probs: {level1_input}")
    print(f"  Meta predict_proba: {meta_output}")
    print(f"  Meta predict: {meta_pred} (0=Suppressed, 1=Unsuppressed)")

print("\n" + "=" * 60)
print("META MODEL CLASSES:", meta_model.classes_)
print("=" * 60)

# Check the decision boundary
print("\nChecking decision boundary:")
print("-" * 60)
for unsup_prob in [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
    sup_prob = 1.0 - unsup_prob
    level1_input = np.array([[sup_prob, unsup_prob]])
    meta_pred = meta_model.predict(level1_input)[0]
    meta_proba = meta_model.predict_proba(level1_input)[0]
    print(f"Level1 [Sup:{sup_prob:.1f}, Unsup:{unsup_prob:.1f}] -> Meta pred: {meta_pred}, proba: {meta_proba}")
