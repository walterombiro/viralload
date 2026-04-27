import pickle
import numpy as np
import pandas as pd
import sys

# Load new model
try:
    with open('model.pkl', 'rb') as f:
        model_dict = pickle.load(f)
    
    scaler = model_dict['scaler']
    level1_model = model_dict['level1_model']
    meta_model = model_dict['super_meta_model']
    
    print("Model loaded successfully!")
    print(f"Level1 model type: {type(level1_model).__name__}")
    print(f"Meta model type: {type(meta_model).__name__}")
    print(f"Level1 classes: {level1_model.classes_}")
    print(f"Meta classes: {meta_model.classes_}")
    
    # Test on a simple input
    test_input = np.random.randn(1, 25)
    test_input_scaled = scaler.transform(test_input)
    
    level1_proba = level1_model.predict_proba(test_input_scaled)
    meta_proba = meta_model.predict_proba(level1_proba)
    
    print(f"\nTest prediction:")
    print(f"Level1 proba: {level1_proba}")
    print(f"Meta proba: {meta_proba}")
    print(f"\nModel is working!")
    
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
