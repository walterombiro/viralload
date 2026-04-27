import pickle
import pandas as pd
import numpy as np

with open('model.pkl', 'rb') as f:
    model_dict = pickle.load(f)
scaler = model_dict['scaler']
level1_model = model_dict['level1_model']
meta_model = model_dict['super_meta_model']

df = pd.read_csv('Clean_Data.csv')
df.columns = df.columns.str.lower()

feature_map = {
    'subcounty': 'subcounty', 'age': 'age', 'gender': 'gender', 'marital_status': 'marital_status',
    'occupation': 'occupation', 'education_level': 'education_level', 'person_present': 'person_present',
    'differentiated_care': 'differentiated_care', 'months_on_art': 'months_on_art', 'time_to_linkage': 'time_to_linkage',
    'baseline_who_staging': 'baseline_who_staging', 'current_who_staging': 'current_who_staging',
    'start_regimen_line': 'start_regimen_line', 'current_regimen_line': 'current_regimen_line', 'arv_adherence': 'arv_adherence',
    'dm_screening_result': 'dm_screening_result', 'nutrition_status': 'nutrition_status', 'tb_status_within_last_6_months': 'tb_status_within_last_6_months',
    'visit_type': 'visit_type', 'next_appointment_reason': 'next_appointment_reason', 'start_regimen': 'start_regimen',
    'current_regimen': 'current_regimen', 'appointment_consent': 'appointment_consent', 'age_category': 'age', 'months_on_art_cat': 'months_on_art'
}

categorical_features = [f for f in scaler.feature_names_in_ if f in ['subcounty', 'gender', 'marital_status', 'occupation', 'education_level', 'person_present', 'differentiated_care', 'time_to_linkage', 'baseline_who_staging', 'current_who_staging', 'start_regimen_line', 'current_regimen_line', 'arv_adherence', 'dm_screening_result', 'nutrition_status', 'tb_status_within_last_6_months', 'visit_type', 'next_appointment_reason', 'start_regimen', 'current_regimen', 'appointment_consent', 'age_category', 'months_on_art_cat']]

bins = [0, 12, 24, 36, 48, 60, 120, float('inf')]
labels = ['0-12', '12-24', '24-36', '36-48', '48-60', '60-120', '120+']

age_category_labels = []
if 'age_groups' in df.columns:
    age_category_labels = sorted(df['age_groups'].dropna().astype(str).unique().tolist())
elif any(c.startswith('age_range_') for c in df.columns):
    age_category_labels = sorted([c.replace('age_range_', '') for c in df.columns if c.startswith('age_range_')])
else:
    age_category_labels = labels

from sklearn.preprocessing import LabelEncoder
encoders = {}
for col in categorical_features:
    if col in df.columns:
        encoders[col] = LabelEncoder()
        encoders[col].fit(df[col].astype(str))
    else:
        prefix = f"{col}_"
        candidates = [c for c in df.columns if c.startswith(prefix)]
        if candidates:
            unique_vals = [c.replace(prefix, '') for c in candidates]
            encoders[col] = LabelEncoder()
            encoders[col].fit(unique_vals)

if 'months_on_art_cat' in categorical_features:
    df['months_on_art_cat'] = pd.cut(df['months_on_art'], bins=bins, labels=labels, right=False)
    encoders['months_on_art_cat'] = LabelEncoder()
    encoders['months_on_art_cat'].fit(labels)

if 'age_category' in categorical_features:
    encoders['age_category'] = LabelEncoder()
    encoders['age_category'].fit(age_category_labels)


def age_to_category(age):
    try:
        age=float(age)
    except Exception:
        return age_category_labels[0]
    for label in age_category_labels:
        if '+' in label:
            low=float(label.replace('+',''))
            if age>=low:
                return label
        else:
            low,high=[float(x) for x in label.split('-')]
            if low<=age<=high:
                return label
    return age_category_labels[0]


def safe_transform(enc, val):
    if val is None or str(val).strip()=='':
        return enc.transform([enc.classes_[0]])[0]
    try:
        return enc.transform([str(val)])[0]
    except Exception:
        return enc.transform([enc.classes_[0]])[0]


def preprocess(row_dict):
    processed=[]
    for f in scaler.feature_names_in_:
        if f=='months_on_art_cat':
            months=float(row_dict.get('months_on_art',0) or 0)
            cat=pd.cut([months],bins=bins,labels=labels,right=False)[0]
            processed.append(safe_transform(encoders[f],cat))
        elif f=='age_category':
            cat=row_dict.get('age_category','')
            if not cat or str(cat).strip()=='':
                cat=age_to_category(row_dict.get('age',0))
            processed.append(safe_transform(encoders[f],cat))
        elif f in encoders:
            processed.append(safe_transform(encoders[f],row_dict.get(f,'')))
        else:
            try:
                processed.append(float(row_dict.get(f,0) or 0))
            except Exception:
                processed.append(0.0)
    return np.array(processed,dtype=float)


def scale(row):
    arr = np.asarray(row).reshape(1,-1)
    return scaler.transform(pd.DataFrame(arr, columns=scaler.feature_names_in_))

count_zeros=0
count_ones=0
for i, row in df.sample(n=2000, random_state=0).iterrows():
    row_dict={}
    for f in scaler.feature_names_in_:
        if f=='months_on_art_cat':
            continue
        if f=='age_category':
            row_dict[f]=age_to_category(row.get('age',0))
        else:
            row_dict[f]=row.get(feature_map.get(f,f), '')
    scaled=scale(preprocess(row_dict))
    lvl=level1_model.predict_proba(scaled)
    meta=meta_model.predict(lvl)
    if meta[0]==0:
        count_zeros+=1
    else:
        count_ones+=1

print('predicted suppressed count', count_zeros)
print('predicted unsuppressed count', count_ones)
print('total', count_zeros+count_ones)
