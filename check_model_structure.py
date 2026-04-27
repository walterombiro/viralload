import pickle

# Load model
with open('model.pkl', 'rb') as f:
    model_dict = pickle.load(f)

scaler = model_dict['scaler']
level1_model = model_dict['level1_model']
meta_model = model_dict['super_meta_model']

print("=" * 70)
print("MODEL STRUCTURE ANALYSIS")
print("=" * 70)

print(f"\nScaler type: {type(scaler)}")
print(f"Scaler features: {len(scaler.feature_names_in_)} features")

print(f"\nLevel1 Model type: {type(level1_model)}")
print(f"Level1 Model: {level1_model}")

print(f"\nMeta Model type: {type(meta_model)}")
print(f"Meta Model: {meta_model}")

# If it's a StackingClassifier, inspect its base models
if hasattr(level1_model, 'estimators_'):
    print(f"\nLevel1 StackingClassifier has {len(level1_model.estimators_)} base estimators:")
    for name, est in level1_model.estimators_:
        print(f"  - {name}: {type(est)}")
    print(f"\nFinal estimator: {level1_model.final_estimator_}")

if hasattr(meta_model, 'estimators_'):
    print(f"\nMeta StackingClassifier has {len(meta_model.estimators_)} base estimators:")
    for name, est in meta_model.estimators_:
        print(f"  - {name}: {type(est)}")
    print(f"\nFinal estimator: {meta_model.final_estimator_}")

print("\n" + "=" * 70)
print("MODEL CLASSES AND CONFIGURATION")
print("=" * 70)

print(f"Level1 classes: {level1_model.classes_}")
print(f"Meta classes: {meta_model.classes_}")
