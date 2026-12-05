import  sys
import joblib
import numpy as np
from features import load_raw, make_features

prefix, out = sys.argv[1], sys.argv[2]
model = joblib.load("models/task11.joblib")
pred = np.clip(np.expm1(model.predict(make_features(load_raw(prefix)))), 0, None)
np.savetxt(out, pred, fmt="%.4f")
print(f"Wrote {len(pred)} predictions to {out}")