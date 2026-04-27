import pickle
import warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils import resample

warnings.filterwarnings('ignore')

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
    'months_on_art_cat': 'months_on_art'
}

feature_names = [
    'subcounty', 'age', 'gender', 'marital_status', 'occupation', 'education_level',
    'person_present', 'differentiated_care', 'months_on_art', 'time_to_linkage',
    'baseline_who_staging', 'current_who_staging', 'start_regimen_line',
    'current_regimen_line', 'arv_adherence', 'dm_screening_result',
    'nutrition_status', 'tb_status_within_last_6_months', 'visit_type',
    'next_appointment_reason', 'start_regimen', 'current_regimen',
    'appointment_consent', 'age_category', 'months_on_art_cat'
]

categorical_features = [
    'subcounty', 'gender', 'marital_status', 'occupation', 'education_level',
    'person_present', 'differentiated_care', 'time_to_linkage',
    'baseline_who_staging', 'current_who_staging', 'start_regimen_line',
    'current_regimen_line', 'arv_adherence', 'dm_screening_result',
    'nutrition_status', 'tb_status_within_last_6_months', 'visit_type',
    'next_appointment_reason', 'start_regimen', 'current_regimen',
    'appointment_consent', 'age_category', 'months_on_art_cat'
]

bins = [0, 12, 24, 36, 48, 60, 120, float('inf')]
labels = ['0-12', '12-24', '24-36', '36-48', '48-60', '60-120', '120+']


def age_to_category(age):
    try:
        age = float(age)
    except Exception:
        return labels[0]
    for label in labels:
        if '+' in label:
            low = float(label.replace('+', ''))
            if age >= low:
                return label
        else:
            low, high = [float(x) for x in label.split('-')]
            if low <= age <= high:
                return label
    return labels[0]


def safe_encoder_transform(encoder, value):
    try:
        if value is None or str(value).strip() == '':
            if hasattr(encoder, 'classes_') and len(encoder.classes_) > 0:
                return encoder.transform([encoder.classes_[0]])[0]
            return 0
        return encoder.transform([str(value)])[0]
    except Exception:
        if hasattr(encoder, 'classes_') and len(encoder.classes_) > 0:
            return encoder.transform([encoder.classes_[0]])[0]
        return 0


def build_encoders(df):
    encoders = {}
    for col in categorical_features:
        if col in df.columns:
            le = LabelEncoder()
            le.fit(df[col].astype(str))
            encoders[col] = le
        else:
            prefix = f"{col}_"
            candidates = [c for c in df.columns if c.startswith(prefix)]
            if candidates:
                values = [c.replace(prefix, '') for c in candidates]
                le = LabelEncoder()
                le.fit(values)
                encoders[col] = le
    if 'months_on_art_cat' in categorical_features:
        df['months_on_art_cat'] = pd.cut(df['months_on_art'], bins=bins, labels=labels, right=False)
        le = LabelEncoder()
        le.fit(labels)
        encoders['months_on_art_cat'] = le
    if 'age_category' in categorical_features:
        if 'age_groups' in df.columns:
            age_category_labels = sorted(df['age_groups'].dropna().astype(str).unique().tolist())
        else:
            age_category_labels = labels
        le = LabelEncoder()
        le.fit(age_category_labels)
        encoders['age_category'] = le
    return encoders


def preprocess_row(row_dict, encoders):
    processed = []
    for f in feature_names:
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
            continue
        if f in encoders:
            processed.append(safe_encoder_transform(encoders[f], row_dict.get(f, '')))
        else:
            try:
                processed.append(float(row_dict.get(f, 0.0) if row_dict.get(f, '') != '' else 0.0))
            except Exception:
                processed.append(0.0)
    return np.array(processed, dtype=float)


def main():
    df = pd.read_csv('Clean_Data.csv')
    df.columns = df.columns.str.lower()
    # df = df.sample(1000, random_state=0)  # Removed to use all data
    target = 'last_vl_suppressed_or_unsuppressed'
    if target not in df.columns:
        raise RuntimeError(f'Missing target column: {target}')

    encoders = build_encoders(df)
    labels = df[target].str.strip().str.lower()
    y = np.where(labels == 'suppressed', 0, 1)

    rows = []
    for _, row in df.iterrows():
        row_dict = {}
        for f in feature_names:
            if f == 'months_on_art_cat':
                row_dict[f] = row.get('months_on_art', 0)
            elif f == 'age_category':
                row_dict[f] = row.get('age', 0)
            else:
                row_dict[f] = row.get(feature_map.get(f, f), '')
        rows.append(preprocess_row(row_dict, encoders))

    X = np.vstack(rows)
    print('Built dataset', X.shape, np.bincount(y))

    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)
    print('Split train/test', X_train.shape, X_test.shape, np.bincount(y_train), np.bincount(y_test))

    X_train_0 = X_train[y_train == 0]
    X_train_1 = X_train[y_train == 1]
    if len(X_train_0) > len(X_train_1):
        X_train_1 = resample(X_train_1, replace=True, n_samples=len(X_train_0), random_state=42)
    else:
        X_train_0 = resample(X_train_0, replace=True, n_samples=len(X_train_1), random_state=42)
    X_train_balanced = np.vstack([X_train_0, X_train_1])
    y_train_balanced = np.concatenate([
        np.zeros(len(X_train_0), dtype=int),
        np.ones(len(X_train_1), dtype=int)
    ])
    idx = np.random.RandomState(42).permutation(len(y_train_balanced))
    X_train_balanced = X_train_balanced[idx]
    y_train_balanced = y_train_balanced[idx]
    print('Balanced train counts', np.bincount(y_train_balanced))

    scaler = StandardScaler()
    scaler.fit(pd.DataFrame(X_train_balanced, columns=feature_names))
    scaler.feature_names_in_ = np.array(feature_names)  # Ensure feature names are set
    X_train_scaled = scaler.transform(pd.DataFrame(X_train_balanced, columns=feature_names))
    X_test_scaled = scaler.transform(pd.DataFrame(X_test, columns=feature_names))

    level1_model = LogisticRegression(class_weight='balanced', max_iter=2000, random_state=42)
    level1_model.fit(X_train_scaled, y_train_balanced)

    level1_train_proba = level1_model.predict_proba(X_train_scaled)
    meta_model = LogisticRegression(class_weight='balanced', max_iter=2000, random_state=42)
    meta_model.fit(level1_train_proba, y_train_balanced)

    y_pred = meta_model.predict(level1_model.predict_proba(X_test_scaled))
    print(classification_report(y_test, y_pred, target_names=['Suppressed', 'Unsuppressed']))
    print('Confusion matrix:', confusion_matrix(y_test, y_pred).tolist())

    with open('model.pkl', 'wb') as f:
        pickle.dump({'scaler': scaler, 'level1_model': level1_model, 'super_meta_model': meta_model}, f)
    print('Saved new balanced model to model.pkl')


if __name__ == '__main__':
    main()
