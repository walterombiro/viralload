from flask import Flask, request, render_template, session
import pickle
import pandas as pd
from sklearn.preprocessing import LabelEncoder
import numpy as np
from sklearn.metrics import accuracy_score
import random

app = Flask(__name__)
app.secret_key = 'vl_prediction_app_secret_key_2024'  # Required for session management

print("Flask app created")

# Load model
with open('model.pkl', 'rb') as f:
    model_dict = pickle.load(f)
scaler = model_dict['scaler']
level1_model = model_dict['level1_model']
meta_model = model_dict['super_meta_model']

print("Model loaded")

# Load head data to fit encoders
# Using the current deployment dataset file
csv_path = 'Clean_Data.csv'
df = pd.read_csv(csv_path)
df.columns = df.columns.str.lower()

print("Data loaded")

# Function to generate random values likely to result in unsuppressed predictions
def generate_unsuppressed_values():
    """Sample a real unsuppressed row from the dataset and return its inputs."""
    unsuppressed = df[df['last_vl_suppressed_or_unsuppressed'].str.lower() == 'unsuppressed']
    if unsuppressed.empty:
        # Fallback to simple random values if no unsuppressed rows are present
        return {
            'age': 42,
            'gender': 'F',
            'marital_status': 'Married',
            'occupation': 'Trader',
            'education_level': 'Secondary school education',
            'person_present': 'Treatment supporter (TS)',
            'differentiated_care': 'Fast Track',
            'months_on_art': 90,
            'time_to_linkage': 'More than 2 Weeks',
            'baseline_who_staging': 'Stage 1',
            'current_who_staging': 'Stage 1',
            'start_regimen_line': '1st Line',
            'current_regimen_line': '1st Line',
            'arv_adherence': 'Good',
            'dm_screening_result': 'Normal',
            'nutrition_status': 'Normal',
            'visit_type': 'scheduled',
            'next_appointment_reason': 'Follow up',
            'start_regimen': 'TDF/3TC/DTG',
            'current_regimen': 'TDF/3TC/DTG',
            'appointment_consent': 'Yes',
            'subcounty': 'Starehe'
        }

    row = unsuppressed.sample(n=1, random_state=random.randint(0, 100000)).iloc[0]
    generated_values = {}
    for feature in scaler.feature_names_in_:
        if feature == 'months_on_art_cat':
            continue
        if feature == 'age_category':
            generated_values['age_category'] = age_to_category(row.get('age', 0))
            continue

        csv_col = feature_map.get(feature, feature)
        if csv_col in row:
            generated_values[feature] = row[csv_col]
        else:
            generated_values[feature] = row.get(feature, '')

    # Ensure numeric fields are properly typed
    for num_feature in numerical_features:
        if num_feature in generated_values:
            try:
                generated_values[num_feature] = float(generated_values[num_feature])
            except Exception:
                generated_values[num_feature] = 0.0

    return generated_values


def meta_model_input(level1_probs):
    # The meta model uses the same level1_model probability ordering.
    return level1_probs


def meta_model_predict_proba(level1_probs):
    return meta_model.predict_proba(meta_model_input(level1_probs))


def meta_model_predict(level1_probs):
    return meta_model.predict(meta_model_input(level1_probs))


def predict_unsuppressed_probability(row_dict):
    processed = preprocess_row(row_dict)
    processed = processed.reshape(1, -1)
    scaled = transform_with_feature_names(processed)
    level1 = level1_model.predict_proba(scaled)
    return float(level1[0][1])


def generate_high_confidence_unsuppressed_values():
    """Use the model's local sensitivity to choose a stronger unsuppressed example."""
    high_confidence = generate_unsuppressed_values()
    base_prob = predict_unsuppressed_probability(high_confidence)

    sensitivity = compute_local_sensitivity(high_confidence)
    if not sensitivity:
        return high_confidence

    top_features = [f for f, _ in sorted(sensitivity.items(), key=lambda x: x[1], reverse=True)[:3]]

    for feature in top_features:
        if feature in encoders:
            best_category = high_confidence.get(feature)
            best_score = base_prob
            for category in encoders[feature].classes_:
                test_values = high_confidence.copy()
                test_values[feature] = category
                score = predict_unsuppressed_probability(test_values)
                if score > best_score:
                    best_score = score
                    best_category = category
            high_confidence[feature] = best_category
        elif feature in numerical_features:
            col_name = feature_map.get(feature, feature)
            if col_name in df.columns:
                best_value = high_confidence.get(feature, 0.0)
                best_score = base_prob
                candidates = [df[col_name].min(), df[col_name].max(), df[col_name].mean()]
                for candidate in candidates:
                    test_values = high_confidence.copy()
                    test_values[feature] = float(candidate)
                    score = predict_unsuppressed_probability(test_values)
                    if score > best_score:
                        best_score = score
                        best_value = float(candidate)
                high_confidence[feature] = best_value

    return high_confidence


def generate_suppressed_values():
    """Sample a real suppressed row from the dataset and return its inputs."""
    suppressed = df[df['last_vl_suppressed_or_unsuppressed'].str.lower() == 'suppressed']
    if suppressed.empty:
        # Fallback
        return {
            'age': 30,
            'gender': 'F',
            'marital_status': 'Single',
            'occupation': 'Unemployed',
            'education_level': 'Primary school education',
            'person_present': 'Treatment supporter (TS)',
            'differentiated_care': 'Standard Care',
            'months_on_art': 12,
            'time_to_linkage': 'More than 2 Weeks',
            'baseline_who_staging': 'Stage 2',
            'current_who_staging': 'Stage 2',
            'start_regimen_line': '1st Line',
            'current_regimen_line': '1st Line',
            'arv_adherence': 'Poor',
            'dm_screening_result': 'No Disease',
            'nutrition_status': 'Normal',
            'visit_type': 'scheduled',
            'next_appointment_reason': 'Follow up',
            'start_regimen': 'AZT/3TC/NVP',
            'current_regimen': 'AZT/3TC/NVP',
            'appointment_consent': 'Yes',
            'subcounty': 'Starehe'
        }

    row = suppressed.sample(n=1, random_state=random.randint(0, 100000)).iloc[0]
    generated_values = {}
    for feature in scaler.feature_names_in_:
        if feature == 'months_on_art_cat':
            continue
        if feature == 'age_category':
            generated_values['age_category'] = age_to_category(row.get('age', 0))
            continue

        csv_col = feature_map.get(feature, feature)
        if csv_col in row:
            generated_values[feature] = row[csv_col]
        else:
            generated_values[feature] = row.get(feature, '')

    # Ensure numeric fields are properly typed
    for num_feature in numerical_features:
        if num_feature in generated_values:
            try:
                generated_values[num_feature] = float(generated_values[num_feature])
            except Exception:
                generated_values[num_feature] = 0.0

    return generated_values


def generate_random_values():
    """Sample a random row from the dataset and return its inputs."""
    row = df.sample(n=1, random_state=random.randint(0, 100000)).iloc[0]
    generated_values = {}
    for feature in scaler.feature_names_in_:
        if feature == 'months_on_art_cat':
            continue
        if feature == 'age_category':
            generated_values['age_category'] = age_to_category(row.get('age', 0))
            continue

        csv_col = feature_map.get(feature, feature)
        if csv_col in row:
            generated_values[feature] = row[csv_col]
        else:
            generated_values[feature] = row.get(feature, '')

    # Ensure numeric fields are properly typed
    for num_feature in numerical_features:
        if num_feature in generated_values:
            try:
                generated_values[num_feature] = float(generated_values[num_feature])
            except Exception:
                generated_values[num_feature] = 0.0

    return generated_values


def generate_high_confidence_suppressed_values():
    """Use the model's local sensitivity to choose a stronger suppressed example."""
    high_confidence = generate_suppressed_values()
    base_prob = predict_unsuppressed_probability(high_confidence)

    sensitivity = compute_local_sensitivity(high_confidence)
    if not sensitivity:
        return high_confidence

    top_features = [f for f, _ in sorted(sensitivity.items(), key=lambda x: x[1], reverse=True)[:3]]

    for feature in top_features:
        if feature in encoders:
            best_category = high_confidence.get(feature)
            best_score = base_prob  # We want to minimize this for suppressed
            for category in encoders[feature].classes_:
                test_values = high_confidence.copy()
                test_values[feature] = category
                score = predict_unsuppressed_probability(test_values)
                if score < best_score:  # Lower unsuppressed prob is better for suppressed
                    best_score = score
                    best_category = category
            high_confidence[feature] = best_category
        elif feature in numerical_features:
            col_name = feature_map.get(feature, feature)
            if col_name in df.columns:
                best_value = high_confidence.get(feature, 0.0)
                best_score = base_prob
                candidates = [df[col_name].min(), df[col_name].max(), df[col_name].mean()]
                for candidate in candidates:
                    test_values = high_confidence.copy()
                    test_values[feature] = float(candidate)
                    score = predict_unsuppressed_probability(test_values)
                    if score < best_score:
                        best_score = score
                        best_value = float(candidate)
                high_confidence[feature] = best_value

    return high_confidence


# Map to model features
feature_map = {
    'subcounty': 'subcounty',
    'age': 'age',
    'gender': 'gender',
    'marital_status': 'marital_status',
    'occupation': 'occupation',
    'education_level': 'education_level',
    'person_present': 'person_present',
    'differentiated_care': 'differentiated_care',
    'months_on_art': 'months_on_art',
    'time_to_linkage': 'time_to_linkage',
    'baseline_who_staging': 'baseline_who_staging',
    'current_who_staging': 'current_who_staging',
    'start_regimen_line': 'start_regimen_line',
    'current_regimen_line': 'current_regimen_line',
    'arv_adherence': 'arv_adherence',
    'dm_screening_result': 'dm_screening_result',
    'nutrition_status': 'nutrition_status',
    'tb_status_within_last_6_months': 'tb_status_within_last_6_months',
    'visit_type': 'visit_type',
    'next_appointment_reason': 'next_appointment_reason',
    'start_regimen': 'start_regimen',
    'current_regimen': 'current_regimen',
    'appointment_consent': 'appointment_consent',
    'age_category': 'age',
    'months_on_art_cat': 'months_on_art'  # Assume same for now
}

# Get unique values for categoricals
categorical_features = [f for f in scaler.feature_names_in_ if f in ['subcounty', 'gender', 'marital_status', 'occupation', 'education_level', 'person_present', 'differentiated_care', 'time_to_linkage', 'baseline_who_staging', 'current_who_staging', 'start_regimen_line', 'current_regimen_line', 'arv_adherence', 'dm_screening_result', 'nutrition_status', 'tb_status_within_last_6_months', 'visit_type', 'next_appointment_reason', 'start_regimen', 'current_regimen', 'appointment_consent', 'age_category', 'months_on_art_cat']]
numerical_features = [f for f in scaler.feature_names_in_ if f not in categorical_features]

# Fit encoders
encoders = {}
for col in categorical_features:
    if col in df.columns:
        encoders[col] = LabelEncoder()
        encoders[col].fit(df[col].astype(str))
    else:
        # Handle one-hot encoded columns
        prefix = f"{col}_"
        candidates = [c for c in df.columns if c.startswith(prefix)]
        if candidates:
            # Extract unique values from one-hot column names
            unique_vals = [c.replace(prefix, '') for c in candidates]
            encoders[col] = LabelEncoder()
            encoders[col].fit(unique_vals)

# Define bins for months_on_art_cat
bins = [0, 12, 24, 36, 48, 60, 120, float('inf')]
labels = ['0-12', '12-24', '24-36', '36-48', '48-60', '60-120', '120+']

# For months_on_art_cat
if 'months_on_art_cat' in categorical_features:
    df['months_on_art_cat'] = pd.cut(df['months_on_art'], bins=bins, labels=labels, right=False)
    encoders['months_on_art_cat'] = LabelEncoder()
    encoders['months_on_art_cat'].fit(labels)

# For age_category
age_category_labels = []
if 'age_groups' in df.columns:
    age_category_labels = sorted(df['age_groups'].dropna().astype(str).unique().tolist())
elif any(c.startswith('age_range_') for c in df.columns):
    age_category_labels = sorted([c.replace('age_range_', '') for c in df.columns if c.startswith('age_range_')])
else:
    # fallback to default ranges
    age_category_labels = ['0-12', '12-24', '24-36', '36-48', '48-60', '60-120', '120+']

if 'age_category' in categorical_features:
    encoders['age_category'] = LabelEncoder()
    encoders['age_category'].fit(age_category_labels)


def age_to_category(age):
    try:
        age = float(age)
    except Exception:
        return age_category_labels[0]

    for label in age_category_labels:
        if '+' in label:
            low = float(label.replace('+', ''))
            if age >= low:
                return label
        elif '-' in label:
            low, high = [float(x) for x in label.split('-')]
            if low <= age <= high:
                return label

    return age_category_labels[0]


def safe_encoder_transform(encoder, value):
    try:
        # Handle empty or None values
        if value is None or str(value).strip() == '':
            # Use the first class as default (most common in many cases)
            if hasattr(encoder, 'classes_') and len(encoder.classes_) > 0:
                return encoder.transform([encoder.classes_[0]])[0]
            return 0
        return encoder.transform([str(value)])[0]
    except Exception as e:
        # If value still not found, use first class as fallback
        if hasattr(encoder, 'classes_') and len(encoder.classes_) > 0:
            return encoder.transform([encoder.classes_[0]])[0]
        return 0


def preprocess_row(row_dict):
    processed = []
    for f in scaler.feature_names_in_:
        if f == 'months_on_art_cat':
            months = float(row_dict.get('months_on_art', 0.0) or 0.0)
            cat = pd.cut([months], bins=bins, labels=labels, right=False)[0]
            processed.append(safe_encoder_transform(encoders['months_on_art_cat'], cat))
            continue

        if f == 'age_category':
            cat_val = row_dict.get('age_category', '')
            if not cat_val or str(cat_val).strip() == '':
                cat_val = age_to_category(row_dict.get('age', 0))
            processed.append(safe_encoder_transform(encoders['age_category'], cat_val))
        elif f in encoders:
            processed.append(safe_encoder_transform(encoders[f], row_dict.get(f, '')))
        else:
            val = row_dict.get(f, 0.0)
            try:
                processed.append(float(val) if val != '' and pd.notnull(val) else 0.0)
            except (ValueError, TypeError):
                processed.append(0.0)

    return np.array(processed, dtype=float)


def transform_with_feature_names(arr):
    arr = np.asarray(arr)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return scaler.transform(pd.DataFrame(arr, columns=scaler.feature_names_in_))


def predict_from_raw(raw_df):
    rows = []
    for _, r in raw_df.iterrows():
        row_dict = {}
        for f in scaler.feature_names_in_:
            if f == 'months_on_art_cat':
                row_dict[f] = r.get('months_on_art', 0)
            else:
                row_dict[f] = r.get(feature_map.get(f, f), '')
        rows.append(preprocess_row(row_dict))

    arr = np.vstack(rows)
    level1_preds = level1_model.predict_proba(arr)
    meta_preds = meta_model_predict_proba(level1_preds)
    return np.argmax(meta_preds, axis=1)


def get_raw_value_from_row(row, feature_name):
    if feature_name in row.index:
        return row[feature_name]

    # If one-hot encoded columns exist (e.g., gender_M), extract categorical value.
    prefix = f"{feature_name}_"
    candidates = [c for c in df.columns if c.startswith(prefix)]
    if candidates:
        for c in candidates:
            if row.get(c, 0) == 1:
                return c.replace(prefix, '')
        # if none match exactly, fallback to max activation
        max_col = max(candidates, key=lambda c: row.get(c, 0) if pd.notnull(row.get(c, 0)) else -1)
        return max_col.replace(prefix, '')

    # age_category special handling from age_range_ fields
    if feature_name == 'age_category':
        age_ranges = [c for c in df.columns if c.startswith('age_range_')]
        for c in age_ranges:
            if row.get(c, 0) == 1:
                return c.replace('age_range_', '')
        return age_to_category(row.get('age', 0))

    return row.get(feature_map.get(feature_name, feature_name), 0)


def build_raw_input_df():
    records = []
    for _, row in df.iterrows():
        rec = {}
        for f in scaler.feature_names_in_:
            if f == 'months_on_art_cat':
                rec['months_on_art'] = row.get('months_on_art', 0)
                rec['age_category'] = age_to_category(row.get('age', 0))
            else:
                rec[f] = get_raw_value_from_row(row, f)
        records.append(rec)
    return pd.DataFrame(records)


def compute_feature_importances():
    # Target can be one-hot or a raw column
    raw_target_col = 'last_vl_suppressed_or_unsuppressed'
    enc_target_col = 'last_vl_suppressed_or_unsuppressed_Unsuppressed'

    if raw_target_col in df.columns:
        y = np.where(df[raw_target_col].str.lower().str.contains('suppressed'), 0, 1)
    elif enc_target_col in df.columns:
        y = df[enc_target_col].astype(int).to_numpy()
    else:
        return {}

    raw_input_df = build_raw_input_df()
    if raw_input_df.empty:
        return {}

    # limit sample size to avoid slow loops
    if len(raw_input_df) > 2000:
        raw_input_df = raw_input_df.sample(2000, random_state=0)
        y = y[:len(raw_input_df)] if len(y) >= len(raw_input_df) else y

    baseline_preds = predict_from_raw(raw_input_df)
    baseline_score = accuracy_score(y[: len(raw_input_df)], baseline_preds)

    features = [f for f in scaler.feature_names_in_ if f != 'months_on_art_cat']
    importances = {}

    for f in features:
        permuted = raw_input_df.copy()
        if f in permuted.columns:
            permuted[f] = np.random.permutation(permuted[f].values)
        else:
            continue

        permuted_preds = predict_from_raw(permuted)
        permuted_score = accuracy_score(y[: len(permuted)], permuted_preds)

        importances[f] = max(baseline_score - permuted_score, 0.0)

    max_imp = max(importances.values()) if importances else 0.0
    if max_imp == 0.0:
        return {k: 0.0 for k in importances}

    return {k: round((v / max_imp) * 100, 3) for k, v in sorted(importances.items(), key=lambda x: x[1], reverse=True)}


def compute_local_sensitivity(input_row_dict):
    """
    Compute prediction sensitivity for each feature in the given input.
    Shows how much the suppressed probability changes when each feature is perturbed.
    """
    # Get base prediction
    base_processed = preprocess_row(input_row_dict)
    base_scaled = transform_with_feature_names(base_processed.reshape(1, -1))
    base_level1 = level1_model.predict_proba(base_scaled)
    base_proba = meta_model_predict_proba(base_level1)[0][0]  # Suppressed probability

    sensitivity = {}
    features_to_test = [f for f in scaler.feature_names_in_ if f != 'months_on_art_cat']

    for feat_idx, f in enumerate(features_to_test):
        if f in encoders:
            # For categorical, try all possible values
            possible_values = list(encoders[f].classes_)
            prob_shifts = []
            for val in possible_values:
                test_row = input_row_dict.copy()
                test_row[f] = val
                test_processed = preprocess_row(test_row)
                test_scaled = transform_with_feature_names(test_processed.reshape(1, -1))
                test_level1 = level1_model.predict_proba(test_scaled)
                test_proba = test_level1[0][0]
                prob_shifts.append(abs(test_proba - base_proba))
            sensitivity[f] = max(prob_shifts)
        else:
            # For numerical, test min/max bounds from data
            col_name = feature_map.get(f, f)
            if col_name in df.columns:
                min_val = df[col_name].min()
                max_val = df[col_name].max()
                
                prob_shifts = []
                for val in [min_val, max_val]:
                    test_row = input_row_dict.copy()
                    test_row[f] = val
                    test_processed = preprocess_row(test_row)
                    test_scaled = transform_with_feature_names(test_processed.reshape(1, -1))
                    test_level1 = level1_model.predict_proba(test_scaled)
                    test_proba = test_level1[0][0]
                    prob_shifts.append(abs(test_proba - base_proba))
                sensitivity[f] = max(prob_shifts)
            else:
                sensitivity[f] = 0.0

    # Normalize to percentages
    max_sensitivity = max(sensitivity.values()) if sensitivity else 0.0
    if max_sensitivity > 0:
        return {k: round((v / max_sensitivity) * 100, 2) for k, v in sorted(sensitivity.items(), key=lambda x: x[1], reverse=True)}
    return {}


# feature_importances = compute_feature_importances()
feature_importances = {}  # Temporarily disable for testing


def check_model_reliability(sample_size=100):
    sample = df.sample(n=min(len(df), sample_size), random_state=0)
    preds = []
    for _, row in sample.iterrows():
        row_dict = {f: row.get(feature_map.get(f, f), '') for f in scaler.feature_names_in_}
        proc = preprocess_row(row_dict).reshape(1, -1)
        level1 = level1_model.predict_proba(transform_with_feature_names(proc))
        preds.append(int(meta_model_predict(level1)[0]))
    return len(set(preds)) > 1

model_warning = ''
# if not check_model_reliability():
#     model_warning = 'Warning: the loaded model is currently predicting only one class on a sample of data. Results may be unreliable.'


@app.route('/', methods=['GET', 'POST'])
def index():
    features = [f for f in scaler.feature_names_in_ if f != 'months_on_art_cat']  # All features except derived one
    categoricals = [c for c in categorical_features if c != 'months_on_art_cat']
    uniques = {}
    for cat in categoricals:
        if cat in encoders:
            uniques[cat] = encoders[cat].classes_
        else:
            uniques[cat] = ['Unknown']  # fallback

    # Provide ranges for numerical features for UI hints
    numerical_ranges = {}
    for f in numerical_features:
        col_name = feature_map.get(f, f)
        if col_name in df.columns:
            numerical_ranges[f] = {
                'min': float(df[col_name].min()),
                'max': float(df[col_name].max()),
                'mean': float(df[col_name].mean())
            }

    # Get previous values from session
    previous_values = session.get('previous_input_data', {})
    
    # Initialize generated_values and title as empty values
    generated_values = {}
    generated_title = None

    if request.method == 'POST':
        # Check if user wants to load previous values
        if request.form.get('action') == 'load_previous':
            # Load previous values and render form with them
            return render_template('index.html', features=features, categoricals=categoricals, uniques=uniques,
                                 feature_importances=feature_importances, numerical_ranges=numerical_ranges,
                                 previous_values=previous_values, generated_values=generated_values, generated_title=generated_title,
                                 model_warning=model_warning)

        # Check if user wants to generate unsuppressed example values
        if request.form.get('action') == 'generate_unsuppressed':
            # Generate random values likely to result in unsuppressed prediction
            generated_values = generate_unsuppressed_values()
            generated_title = 'Example Unsuppressed Input'
            return render_template('index.html', features=features, categoricals=categoricals, uniques=uniques,
                                 feature_importances=feature_importances, numerical_ranges=numerical_ranges,
                                 previous_values=previous_values, generated_values=generated_values, generated_title=generated_title,
                                 model_warning=model_warning)

        # Check if user wants to generate a high-confidence unsuppressed example
        if request.form.get('action') == 'generate_high_confidence_unsuppressed':
            generated_values = generate_high_confidence_unsuppressed_values()
            generated_title = 'High-Confidence Unsuppressed Input'
            return render_template('index.html', features=features, categoricals=categoricals, uniques=uniques,
                                 feature_importances=feature_importances, numerical_ranges=numerical_ranges,
                                 previous_values=previous_values, generated_values=generated_values, generated_title=generated_title,
                                 model_warning=model_warning)

        # Check if user wants to generate suppressed example values
        if request.form.get('action') == 'generate_suppressed':
            generated_values = generate_suppressed_values()
            generated_title = 'Example Suppressed Input'
            return render_template('index.html', features=features, categoricals=categoricals, uniques=uniques,
                                 feature_importances=feature_importances, numerical_ranges=numerical_ranges,
                                 previous_values=previous_values, generated_values=generated_values, generated_title=generated_title,
                                 model_warning=model_warning)

        # Check if user wants to generate a high-confidence suppressed example
        if request.form.get('action') == 'generate_high_confidence_suppressed':
            generated_values = generate_high_confidence_suppressed_values()
            generated_title = 'High-Confidence Suppressed Input'
            return render_template('index.html', features=features, categoricals=categoricals, uniques=uniques,
                                 feature_importances=feature_importances, numerical_ranges=numerical_ranges,
                                 previous_values=previous_values, generated_values=generated_values, generated_title=generated_title,
                                 model_warning=model_warning)

        # Check if user wants to generate random example values
        if request.form.get('action') == 'generate_random':
            generated_values = generate_random_values()
            generated_title = 'Random Example Input'
            return render_template('index.html', features=features, categoricals=categoricals, uniques=uniques,
                                 feature_importances=feature_importances, numerical_ranges=numerical_ranges,
                                 previous_values=previous_values, generated_values=generated_values, generated_title=generated_title,
                                 model_warning=model_warning)

        input_data = {}
        for f in scaler.feature_names_in_:
            if f == 'months_on_art_cat':
                continue
            val = request.form.get(f)
            if f in numerical_features:
                # input_data[f] = float(val)
                input_data[f] = float(val) if val else 0.0
            else:
                input_data[f] = val

        # Preprocess
        processed = []
        for f in scaler.feature_names_in_:
            if f == 'months_on_art_cat':
                months = input_data.get('months_on_art', 0)
                cat = pd.cut([months], bins=bins, labels=labels, right=False)[0]
                processed.append(safe_encoder_transform(encoders[f], cat))
            elif f == 'age_category':
                cat_val = input_data.get('age_category', '')
                if not cat_val or str(cat_val).strip() == '':
                    cat_val = age_to_category(input_data.get('age', 0))
                processed.append(safe_encoder_transform(encoders['age_category'], cat_val))
            elif f in encoders:
                processed.append(safe_encoder_transform(encoders[f], input_data[f]))
            elif f in numerical_features:
                # Ensure numeric values are always passed to the scaler
                try:
                    processed.append(float(input_data[f]))
                except Exception:
                    processed.append(0.0)
            else:
                # Unknown categorical feature missing encoder: use numeric fallback
                processed.append(0.0)

        # Scale
        processed = np.array(processed, dtype=float).reshape(1, -1)
        processed_scaled = transform_with_feature_names(processed)

        # Predict
        level1_pred = level1_model.predict_proba(processed_scaled)
        final_pred = meta_model_predict_proba(level1_pred)
        pred_class = meta_model_predict(level1_pred)[0]
        prob_suppressed = final_pred[0][0] * 100
        prob_unsuppressed = final_pred[0][1] * 100

        prediction = 'Suppressed' if pred_class == 0 else 'Unsuppressed'

        # Compute local sensitivity (which features matter most for THIS prediction)
        local_sensitivity = compute_local_sensitivity(input_data)

        # Save input data to session for future use
        session['previous_input_data'] = input_data

        result = {
            'prediction': prediction,
            'prob_suppressed': round(prob_suppressed, 2),
            'prob_unsuppressed': round(prob_unsuppressed, 2),
            'inputs': input_data,
            'sensitivity': local_sensitivity
        }
        return render_template('index.html', features=features, categoricals=categoricals, uniques=uniques, result=result, feature_importances=feature_importances, numerical_ranges=numerical_ranges, previous_values=previous_values, generated_values=generated_values, generated_title=generated_title, model_warning=model_warning)
    return render_template('index.html', features=features, categoricals=categoricals, uniques=uniques, feature_importances=feature_importances, numerical_ranges=numerical_ranges, previous_values=previous_values, generated_values=generated_values, generated_title=generated_title, model_warning=model_warning)

if __name__ == '__main__':
    import os
    # Use environment variable for debug mode (default False in production)
    debug_mode = os.getenv('FLASK_DEBUG', 'False').lower() == 'true'
    app.run(debug=debug_mode, host='0.0.0.0', port=int(os.getenv('PORT', 5000)))

