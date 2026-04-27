import pickle
import numpy as np

with open('model.pkl', 'rb') as f:
    model_dict = pickle.load(f)

scaler = model_dict['scaler']
level1_model = model_dict['level1_model']
meta_model = model_dict['super_meta_model']

print('level1 classes:', getattr(level1_model, 'classes_', None))
print('meta classes:', getattr(meta_model, 'classes_', None))
print('meta type:', type(meta_model))
print('has predict_proba', hasattr(meta_model, 'predict_proba'))
print('has predict', hasattr(meta_model, 'predict'))

dummy = np.zeros((1, len(scaler.feature_names_in_)))
print('dummy level1 proba:', level1_model.predict_proba(dummy))
print('dummy meta proba:', meta_model.predict_proba(level1_model.predict_proba(dummy)))
print('dummy meta pred:', meta_model.predict(level1_model.predict_proba(dummy)))
