"""Evaluate the saved model on the held-out split: CIs, PR-AUC, calibration, thresholds, full-data CV."""
import argparse, json
import numpy as np, pandas as pd, joblib
from sklearn.base import clone
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss,
                             accuracy_score, precision_score, recall_score, f1_score, confusion_matrix)
from sklearn.calibration import calibration_curve
from heart_model.data import load_raw

parser = argparse.ArgumentParser()
parser.add_argument("--data", default="processed_cleveland.csv")
parser.add_argument("--artifacts", default="artifacts")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

model = joblib.load(f"{args.artifacts}/model.joblib")
test_df = pd.read_csv(f"{args.artifacts}/test_split.csv")
y_te = test_df.pop("target")
X_te = test_df
proba = model.predict_proba(X_te)[:, 1]

def metrics(yt, p, thr=0.5):
    pr = (p >= thr).astype(int)
    return {"roc_auc": roc_auc_score(yt, p), "accuracy": accuracy_score(yt, pr),
            "recall": recall_score(yt, pr), "precision": precision_score(yt, pr),
            "f1": f1_score(yt, pr)}

point = metrics(y_te, proba)
rng = np.random.default_rng(args.seed)
yt_arr = y_te.values
boot = {k: [] for k in point}
for _ in range(2000):
    idx = rng.integers(0, len(yt_arr), len(yt_arr))
    if len(np.unique(yt_arr[idx])) < 2:
        continue
    for k, v in metrics(yt_arr[idx], proba[idx]).items():
        boot[k].append(v)
ci = {k: [float(np.percentile(boot[k], 2.5)), float(np.percentile(boot[k], 97.5))] for k in point}

print("Held-out test metrics (threshold 0.5) with 95% bootstrap CI:")
for k in point:
    print(f"  {k:10s} {point[k]:.3f}  [{ci[k][0]:.3f}, {ci[k][1]:.3f}]")

pr_auc = average_precision_score(y_te, proba)
brier = brier_score_loss(y_te, proba)
print(f"PR-AUC {pr_auc:.3f} (baseline {y_te.mean():.3f})   Brier {brier:.3f}")

frac_pos, mean_pred = calibration_curve(y_te, proba, n_bins=5, strategy="quantile")
calib = [{"predicted": float(m), "observed": float(f)} for m, f in zip(mean_pred, frac_pos)]

rows = []
for thr in [0.3, 0.4, 0.5, 0.6, 0.7]:
    tn, fp, fn, tp = confusion_matrix(y_te, (proba >= thr).astype(int)).ravel()
    rows.append({"threshold": thr, "recall": tp / (tp + fn), "specificity": tn / (tn + fp),
                 "false_pos": int(fp), "false_neg": int(fn)})
print(pd.DataFrame(rows).round(3).to_string(index=False))

# Full-data repeated CV: a more stable estimate than the 61-row test split
X_all, y_all, _ = load_raw(args.data)
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=args.seed)
cv_auc = cross_val_score(clone(model), X_all, y_all, cv=cv, scoring="roc_auc", n_jobs=-1)
cv_rec = cross_val_score(clone(model), X_all, y_all, cv=cv, scoring="recall", n_jobs=-1)
print(f"Full-data 5x5 CV: ROC-AUC {cv_auc.mean():.3f} ± {cv_auc.std():.3f}, "
      f"recall {cv_rec.mean():.3f} ± {cv_rec.std():.3f}")

json.dump({"test": point, "bootstrap_95ci": ci, "pr_auc": float(pr_auc), "brier": float(brier),
           "base_rate": float(y_te.mean()), "calibration": calib, "threshold_sweep": rows,
           "full_data_cv_roc_auc": [float(cv_auc.mean()), float(cv_auc.std())],
           "full_data_cv_recall": [float(cv_rec.mean()), float(cv_rec.std())]},
          open(f"{args.artifacts}/evaluation_report.json", "w"), indent=2)
print(f"Saved {args.artifacts}/evaluation_report.json")
