import sys
import warnings
import pandas as pd
import numpy as np
warnings.filterwarnings('ignore')
sys.path.append(r'e:\Mbithi\analysis2')
from app import df, preprocess_row, scaler, level1_model, meta_model, feature_map

preds = []
trues = []
for _, row in df.iterrows():
    row_dict = {f: row.get(feature_map.get(f, f), '') for f in scaler.feature_names_in_}
    proc = preprocess_row(row_dict)
    level1 = level1_model.predict_proba(scaler.transform(proc.reshape(1, -1)))
    pred = int(meta_model.predict(level1)[0])
    preds.append(pred)
    trues.append(0 if str(row['last_vl_suppressed_or_unsuppressed']).strip().lower() == 'suppressed' else 1)

unique_preds, counts_preds = np.unique(preds, return_counts=True)
unique_trues, counts_trues = np.unique(trues, return_counts=True)
print('pred_counts', dict(zip(unique_preds.tolist(), counts_preds.tolist())))
print('true_counts', dict(zip(unique_trues.tolist(), counts_trues.tolist())))
