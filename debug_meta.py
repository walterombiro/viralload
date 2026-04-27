import pickle
with open('model.pkl','rb') as f:
    md = pickle.load(f)
meta = md['super_meta_model']
print('coef', meta.coef_)
print('intercept', meta.intercept_)
print('classes', meta.classes_)
