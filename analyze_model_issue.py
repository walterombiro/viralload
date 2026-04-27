import pickle
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, roc_auc_score, roc_curve
from sklearn.preprocessing import LabelEncoder

# Load both data and model
with open('model.pkl', 'rb') as f:
    model_dict = pickle.load(f)

scaler = model_dict['scaler']
level1_model = model_dict['level1_model']

df = pd.read_csv('Clean_Data.csv')
df.columns = df.columns.str.lower()

# Get the y values for the entire dataset
labels = df['last_vl_suppressed_or_unsuppressed'].str.strip().str.lower()
y_true = np.where(labels == 'suppressed', 0, 1)

print("=" * 70)
print("MODEL PERFORMANCE ANALYSIS")
print("=" * 70)

print(f"\nDataset composition:")
print(f"  Suppressed (Class 0): {np.sum(y_true == 0)} ({np.sum(y_true == 0)/len(y_true)*100:.1f}%)")
print(f"  Unsuppressed (Class 1): {np.sum(y_true == 1)} ({np.sum(y_true == 1)/len(y_true)*100:.1f}%)")
print(f"  Total: {len(y_true)}")

print(f"\nModel classes: {level1_model.classes_}")
print(f"Model intercept: {level1_model.intercept_}")
print(f"Model coef shape: {level1_model.coef_.shape}")
print(f"Model coef range: min={level1_model.coef_.min():.4f}, max={level1_model.coef_.max():.4f}")

# Check on a sample
sample_indices = np.random.RandomState(42).choice(len(df), size=100, replace=False)
print(f"\nSample predictions (100 random samples):")

sample_probs = []
for idx in sample_indices:
    # We don't have the raw features to preprocess, so we'll just show class distribution
    pass

# Instead, let's check the model's probability distribution on the whole dataset
print("\nModel probability statistics (on raw level1 logits - if accessible):")
print(f"  Class weights in final model: {level1_model.class_weight}")

# Check model prediction distribution
print("\nChecking if model can produce varied probabilities:")
print("  Testing with synthetic feature vectors...")

# Create test vectors
test_vectors = np.random.randn(100, level1_model.coef_.shape[1])
test_probs = level1_model.predict_proba(test_vectors)

print(f"  Min probability for Unsuppressed: {test_probs[:, 1].min():.6f}")
print(f"  Max probability for Unsuppressed: {test_probs[:, 1].max():.6f}")
print(f"  Mean probability for Unsuppressed: {test_probs[:, 1].mean():.6f}")
print(f"  Std deviation: {test_probs[:, 1].std():.6f}")

print("\n" + "=" * 70)
print("CONCLUSION:")
print("=" * 70)
if test_probs[:, 1].std() < 0.01:
    print("⚠️  MODEL IS PRODUCING NEARLY CONSTANT PROBABILITIES")
    print("This indicates the model failed to learn meaningful patterns.")
    print("The training data balancing may have caused overfitting or convergence issues.")
else:
    print(f"Model can produce varied outputs (std: {test_probs[:, 1].std():.4f})")

print("\nRECOMMENDED ACTIONS:")
print("1. Retrain the model with different hyperparameters")
print("2. Use class_weight ratio matching the actual data distribution (7:1)")
print("3. Skip the meta model stacking - use only Level1 model")
print("4. Consider ensemble methods or different algorithms")
print("5. Add feature engineering or feature selection")
