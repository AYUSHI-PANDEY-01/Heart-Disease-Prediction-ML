"""Split, tune C with repeated stratified CV on the training set, fit, and save artifacts."""
import argparse, json
import joblib
from sklearn.model_selection import train_test_split, RepeatedStratifiedKFold, GridSearchCV
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score
from heart_model.data import load_raw, cleaned_frame
from heart_model.model import build_pipeline

parser = argparse.ArgumentParser()
parser.add_argument("--data", default="processed_cleveland.csv")
parser.add_argument("--out", default="artifacts")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

X, y, info = load_raw(args.data)
print(f"Loaded {info['rows']} rows, duplicates removed: {info['duplicates_removed']}")
print(f"Class balance: {y.value_counts().to_dict()}")

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=args.seed)
grid = GridSearchCV(
    build_pipeline(X.columns.tolist()),
    {"clf__C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10]},
    cv=RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=args.seed),
    scoring="roc_auc", n_jobs=-1,
)
grid.fit(X_tr, y_tr)
best = grid.best_estimator_
best_idx = grid.best_index_
cv_mean, cv_std = grid.best_score_, grid.cv_results_["std_test_score"][best_idx]
print(f"Best C={grid.best_params_['clf__C']}  CV ROC-AUC {cv_mean:.3f} ± {cv_std:.3f}")

proba = best.predict_proba(X_te)[:, 1]
pred = (proba >= 0.5).astype(int)
test = {"roc_auc": roc_auc_score(y_te, proba), "accuracy": accuracy_score(y_te, pred),
        "precision": precision_score(y_te, pred), "recall": recall_score(y_te, pred),
        "f1": f1_score(y_te, pred)}
print("Test:", {k: round(v, 3) for k, v in test.items()})

joblib.dump(best, f"{args.out}/model.joblib")
cleaned_frame(X, y).to_csv(f"{args.out}/cleaned_data.csv", index=False)
json.dump({"seed": args.seed, "data_info": info, "best_C": grid.best_params_["clf__C"],
           "cv_roc_auc_mean": cv_mean, "cv_roc_auc_std": float(cv_std),
           "test": {k: float(v) for k, v in test.items()}},
          open(f"{args.out}/training_report.json", "w"), indent=2)
# Save the split so evaluate.py uses exactly the same held-out rows
X_te.assign(target=y_te.values).to_csv(f"{args.out}/test_split.csv", index=False)
print(f"Artifacts written to {args.out}/")
