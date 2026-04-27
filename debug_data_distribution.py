import pickle
import pandas as pd
from sklearn.preprocessing import LabelEncoder
import numpy as np
import random

# Load model
with open('model.pkl', 'rb') as f:
    model_dict = pickle.load(f)
scaler = model_dict['scaler']
level1_model = model_dict['level1_model']
meta_model = model_dict['super_meta_model']

# Load data
csv_path = 'Clean_Data.csv'
df = pd.read_csv(csv_path)
df.columns = df.columns.str.lower()

print("UNSUPPRESSED SAMPLES FROM DATA:")
print("=" * 60)

unsuppressed = df[df['last_vl_suppressed_or_unsuppressed'].str.lower() == 'unsuppressed']
print(f"Total unsuppressed samples: {len(unsuppressed)}")

if len(unsuppressed) > 0:
    print("\nSampling 5 random unsuppressed patients:")
    sample = unsuppressed.sample(n=min(5, len(unsuppressed)), random_state=42)
    for idx, (_, row) in enumerate(sample.iterrows(), 1):
        print(f"\nUnsuppressed Sample {idx}:")
        print(f"  Status: {row.get('last_vl_suppressed_or_unsuppressed', 'N/A')}")
        for col in ['gender', 'age', 'arv_adherence', 'months_on_art']:
            if col in row.index:
                print(f"    {col}: {row[col]}")
else:
    print("No unsuppressed samples in dataset!")

print("\n" + "=" * 60)
print("SUPPRESSED SAMPLES FROM DATA:")
print("=" * 60)

suppressed = df[df['last_vl_suppressed_or_unsuppressed'].str.lower() == 'suppressed']
print(f"Total suppressed samples: {len(suppressed)}")

if len(suppressed) > 0:
    print("\nSampling 5 random suppressed patients:")
    sample = suppressed.sample(n=min(5, len(suppressed)), random_state=42)
    for idx, (_, row) in enumerate(sample.iterrows(), 1):
        print(f"\nSuppressed Sample {idx}:")
        print(f"  Status: {row.get('last_vl_suppressed_or_unsuppressed', 'N/A')}")
        for col in ['gender', 'age', 'arv_adherence', 'months_on_art']:
            if col in row.index:
                print(f"    {col}: {row[col]}")
else:
    print("No suppressed samples in dataset!")

print("\n" + "=" * 60)
print("MODEL CLASS DISTRIBUTION ANALYSIS:")
print("=" * 60)
print(f"Level1 model classes: {level1_model.classes_}")
print(f"Meta model classes: {meta_model.classes_}")
