"""Data loading and cleaning. Cleaning rules applied here, not inside the model."""
import pandas as pd

TARGET_RAW = "num"
NOMINAL = ["cp", "restecg", "slope", "thal"]   # unordered categories -> one-hot


def load_raw(path):
    """Read the CSV, treat "?" as missing, remove exact duplicates, and binarize the target.

    Target: 0 = no disease, 1 = disease present (num in 1..4).
    Imputation and encoding happen inside the model pipeline to avoid leakage.
    """
    df = pd.read_csv(path, na_values="?")
    n_dupes = int(df.duplicated().sum())
    if n_dupes:
        df = df.drop_duplicates()
    y = (df[TARGET_RAW] > 0).astype(int)
    X = df.drop(columns=TARGET_RAW)
    return X, y, {"rows": len(df), "duplicates_removed": n_dupes}


def cleaned_frame(X, y):
    """Human-readable cleaned table (mode-imputed, one-hot encoded) for inspection."""
    out = X.copy()
    for c in ["ca", "thal"]:
        out[c] = out[c].fillna(out[c].mode()[0])
    out = pd.get_dummies(out, columns=NOMINAL, prefix=NOMINAL, drop_first=True, dtype=int)
    out["target"] = y.values
    return out
