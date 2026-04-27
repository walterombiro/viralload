import pickle
model = pickle.load(open('model.pkl', 'rb'))
print('Type:', type(model))
if isinstance(model, dict):
    print('Keys:', list(model.keys()))
    for key, value in model.items():
        print(f'{key}: {type(value)}')
        if hasattr(value, 'feature_names_in_'):
            print(f'  Features: {value.feature_names_in_}')
        if hasattr(value, 'classes_'):
            print(f'  Classes: {value.classes_}')
        if hasattr(value, 'estimators_'):
            print(f'  Estimators: {len(value.estimators_)}')
            for i, est in enumerate(value.estimators_):
                print(f'    {i}: {type(est)}')
        if hasattr(value, 'final_estimator_'):
            print(f'  Final estimator: {type(value.final_estimator_)}')
else:
    print('Features:', getattr(model, 'feature_names_in_', 'No'))
    print('Classes:', getattr(model, 'classes_', 'No'))