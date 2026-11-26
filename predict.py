"""Score new patients. Input CSV needs the 13 original feature columns (no 'num')."""
import argparse
import joblib, pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("input_csv")
parser.add_argument("--artifacts", default="artifacts")
parser.add_argument("--threshold", type=float, default=0.5)
args = parser.parse_args()

model = joblib.load(f"{args.artifacts}/model.joblib")
X = pd.read_csv(args.input_csv, na_values="?")
X = X.drop(columns=[c for c in ["num", "target"] if c in X.columns])
proba = model.predict_proba(X)[:, 1]
out = X.copy()
out["risk_probability"] = proba.round(3)
out["prediction"] = (proba >= args.threshold).astype(int)
print(out[["risk_probability", "prediction"]].to_string())
