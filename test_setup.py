import pickle
import pandas as pd
from sklearn.preprocessing import LabelEncoder
import numpy as np

print("Testing basic setup...")

# Load model
with open('model.pkl', 'rb') as f:
    model_dict = pickle.load(f)
scaler = model_dict['scaler']

print("Model loaded")

# Load data
csv_path = 'Clean_Data.csv'
df = pd.read_csv(csv_path)
df.columns = df.columns.str.lower()

print("Data loaded")

# Get unique values for categoricals
categorical_features = [f for f in scaler.feature_names_in_ if f in ['subcounty', 'gender', 'marital_status', 'occupation', 'education_level', 'person_present', 'differentiated_care', 'time_to_linkage', 'baseline_who_staging', 'current_who_staging', 'start_regimen_line', 'current_regimen_line', 'arv_adherence', 'dm_screening_result', 'nutrition_status', 'tb_status_within_last_6_months', 'visit_type', 'next_appointment_reason', 'start_regimen', 'current_regimen', 'appointment_consent', 'age_category', 'months_on_art_cat']]

print(f"Categorical features: {len(categorical_features)}")

# Fit encoders
encoders = {}
for col in categorical_features:
    if col in df.columns:
        encoders[col] = LabelEncoder()
        encoders[col].fit(df[col].astype(str))
        print(f'Fitted encoder for {col}: {len(encoders[col].classes_)} classes')
    else:
        # Handle one-hot encoded columns
        prefix = f"{col}_"
        candidates = [c for c in df.columns if c.startswith(prefix)]
        if candidates:
            # Extract unique values from one-hot column names
            unique_vals = [c.replace(prefix, '') for c in candidates]
            encoders[col] = LabelEncoder()
            encoders[col].fit(unique_vals)
            print(f'Fitted encoder for {col} (one-hot): {len(encoders[col].classes_)} classes')
        else:
            print(f'No encoder fitted for {col}')

print("Encoders fitted")
print(f"Total encoders: {len(encoders)}")

# Test route setup
features = [f for f in scaler.feature_names_in_ if f != 'months_on_art_cat']
categoricals = [c for c in categorical_features if c != 'months_on_art_cat']
uniques = {}
for cat in categoricals:
    if cat in encoders:
        uniques[cat] = encoders[cat].classes_
        print(f"Uniques for {cat}: {len(uniques[cat])} values")
    else:
        uniques[cat] = ['Unknown']
        print(f"No uniques for {cat}")

print("Route setup test completed successfully")