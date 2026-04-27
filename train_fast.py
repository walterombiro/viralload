import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.utils.class_weight import compute_class_weight
import warnings

warnings.filterwarnings('ignore')

print("Loading data...")
df = pd.read_csv('Clean_Data.csv')
df.columns = df.columns.str.lower()

feature_names = [
    'subcounty', 'age', 'gender', 'marital_status', 'occupation', 'education_level',
    'person_present', 'differentiated_care', 'months_on_art', 'time_to_linkage',
    'baseline_who_staging', 'current_who_staging', 'start_regimen_line',
    'current_regimen_line', 'arv_adherence', 'dm_screening_result',
    'nutrition_status', 'tb_status_within_last_6_months', 'visit_type',
    'next_appointment_reason', 'start_regimen', 'current_regimen',
    'appointment_consent', 'age_category', 'months_on_art_cat'
]

# Create age_category in a vectorized way
df['age_category'] = pd.cut(df['age'], bins=[0, 12, 24, 36, 48, 60, 120, float('inf')], 
                             labels=['0-12', '12-24', '24-36', '36-48', '48-60', '60-120', '120+'])

# Create months_on_art_cat
df['months_on_art_cat'] = pd.cut(df['months_on_art'], bins=[0, 12, 24, 36, 48, 60, 120, float('inf')],
                                  labels=['0-12', '12-24', '24-36', '36-48', '48-60', '60-120', '120+'])

print(f"Data shape: {df.shape}")

# Get target
target = 'last_vl_suppressed_or_unsuppressed'
y = np.where(df[target].str.lower().str.strip() == 'suppressed', 0, 1)
print(f'Target distribution: Suppressed={np.sum(y==0)}, Unsuppressed={np.sum(y==1)}')

# Prepare features - use only numeric and categorical that exist
categorical_to_encode = [f for f in feature_names if f in df.columns]

# Create encoders and encode
print("Encoding categorical features...")
X_encoded = []
encoders = {}

for col in feature_names:
    if col in df.columns:
        # Encode categorical
        le = LabelEncoder()
        encoded_vals = le.fit_transform(df[col].astype(str).fillna('missing'))
        X_encoded.append(encoded_vals)
        encoders[col] = le
    else:
        # If column doesn't exist, create dummy zeros
        X_encoded.append(np.zeros(len(df)))

X = np.column_stack(X_encoded).astype(float)
print(f'Feature matrix shape: {X.shape}')

# Split
print("Splitting data...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Scale
print("Scaling...")
scaler = StandardScaler()
scaler.fit(X_train)
scaler.feature_names_in_ = np.array(feature_names)
X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Get class weights
class_weights = compute_class_weight('balanced', classes=np.array([0, 1]), y=y)
class_weight_dict = {0: class_weights[0], 1: class_weights[1]}
print(f'Class weight ratio: {class_weight_dict[1]/class_weight_dict[0]:.2f}')

# Train Level 1
print("Training Level 1 model...")
level1_model = LogisticRegression(class_weight=class_weight_dict, max_iter=2000, random_state=42)
level1_model.fit(X_train_scaled, y_train)

# Get probabilities
level1_train_proba = level1_model.predict_proba(X_train_scaled)
level1_test_proba = level1_model.predict_proba(X_test_scaled)

# Train Meta
print("Training Meta model...")
meta_model = LogisticRegression(class_weight=class_weight_dict, max_iter=2000, random_state=42)
meta_model.fit(level1_train_proba, y_train)

# Evaluate
y_pred = meta_model.predict(level1_test_proba)
print('\nClassification Report:')
print(classification_report(y_test, y_pred, target_names=['Suppressed', 'Unsuppressed']))

# Save
with open('model.pkl', 'wb') as f:
    pickle.dump({
        'scaler': scaler,
        'level1_model': level1_model,
        'super_meta_model': meta_model
    }, f)

print('\n✓ Model saved successfully!')
