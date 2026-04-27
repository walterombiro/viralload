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

print('total rows', len(df))
print('suppressed rows', len(df[df['last_vl_suppressed_or_unsuppressed'].str.lower()=='suppressed']))
print('unsuppressed rows', len(df[df['last_vl_suppressed_or_unsuppressed'].str.lower()=='unsuppressed']))

# build encoders and data structures from app logic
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

# age category labels as app does
bins = [0, 12, 24, 36, 48, 60, 120, float('inf')]
labels = ['0-12', '12-24', '24-36', '36-48', '48-60', '60-120', '120+']

age_category_labels = []
if 'age_groups' in df.columns:
    age_category_labels = sorted(df['age_groups'].dropna().astype(str).unique().tolist())
elif any(c.startswith('age_range_') for c in df.columns):
    age_category_labels = sorted([c.replace('age_range_', '') for c in df.columns if c.startswith('age_range_')])
else:
    age_category_labels = labels

encoders = {}
for col in categorical_features:
    if col in df.columns:
        from sklearn.preprocessing import LabelEncoder
        encoders[col] = LabelEncoder()
        encoders[col].fit(df[col].astype(str))
    else:
        prefix = f"{col}_"
        candidates = [c for c in df.columns if c.startswith(prefix)]
        if candidates:
            unique_vals = [c.replace(prefix, '') for c in candidates]
            from sklearn.preprocessing import LabelEncoder
            encoders[col] = LabelEncoder()
            encoders[col].fit(unique_vals)

if 'months_on_art_cat' in categorical_features:
    df['months_on_art_cat'] = pd.cut(df['months_on_art'], bins=bins, labels=labels, right=False)
    from sklearn.preprocessing import LabelEncoder
    encoders['months_on_art_cat'] = LabelEncoder()
    encoders['months_on_art_cat'].fit(labels)

if 'age_category' in categorical_features:
    from sklearn.preprocessing import LabelEncoder
    encoders['age_category'] = LabelEncoder()
    encoders['age_category'].fit(age_category_labels)


def age_to_category(age):
    try:
        age = float(age)
    except Exception:
        return age_category_labels[0]
    for label in age_category_labels:
        if '+' in label:
            low = float(label.replace('+',''))
            if age >= low:
                return label
        elif '-' in label:
            low, high = [float(x) for x in label.split('-')]
            if low <= age <= high:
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
            cat = pd.cut([months], bins=bins, labels=labels, right=False)[0]
            processed.append(safe_transform(encoders[f], cat))
        elif f=='age_category':
            cat_val = row_dict.get('age_category','')
            if not cat_val or str(cat_val).strip()=='':
                cat_val=age_to_category(row_dict.get('age',0))
            processed.append(safe_transform(encoders[f], cat_val))
        elif f in encoders:
            processed.append(safe_transform(encoders[f], row_dict.get(f,'')))
        else:
            try:
                processed.append(float(row_dict.get(f,0) or 0))
            except Exception:
                processed.append(0.0)
    return np.array(processed,dtype=float)

orow = df[df['last_vl_suppressed_or_unsuppressed'].str.lower()=='unsuppressed'].iloc[0]
row_vals = {}
for f in scaler.feature_names_in_:
    if f=='months_on_art_cat':
        continue
    if f=='age_category':
        row_vals[f] = age_to_category(orow.get('age',0))
    else:
        row_vals[f] = orow.get(feature_map.get(f,f),'')

processed = preprocess(row_vals).reshape(1,-1)
scaled = scaler.transform(pd.DataFrame(processed, columns=scaler.feature_names_in_))
level1 = level1_model.predict_proba(scaled)
meta = meta_model.predict_proba(level1)
print('unsuppressed raw row first 5', list(row_vals.items())[:10])
print('level1 prob', level1)
print('meta prob', meta)
print('meta pred', meta_model.predict(level1))

# test a random input from form-like values
sample = {'age':50,'gender':'M','marital_status':'Married','occupation':'Farmer','education_level':'Secondary school education','person_present':'Treatment supporter (TS)','differentiated_care':'Fast Track','months_on_art':20,'time_to_linkage':'More than 2 Weeks','baseline_who_staging':'Stage 1','current_who_staging':'Stage 2','start_regimen_line':'1st Line','current_regimen_line':'1st Line','arv_adherence':'Poor','dm_screening_result':'Normal','nutrition_status':'Normal','visit_type':'scheduled','next_appointment_reason':'Follow up','start_regimen':'TDF/3TC/DTG','current_regimen':'TDF/3TC/DTG','appointment_consent':'Yes','subcounty':'Starehe'}
processed = preprocess(sample).reshape(1,-1)
scaled = scaler.transform(pd.DataFrame(processed, columns=scaler.feature_names_in_))
level1 = level1_model.predict_proba(scaled)
meta = meta_model.predict_proba(level1)
print('sample form level1 prob', level1)
print('sample form meta prob', meta)
print('sample pred', meta_model.predict(level1))
