"""Model definition: preprocessing plus regularized logistic regression."""
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from .data import NOMINAL


def build_pipeline(feature_names, C=1.0):
    numeric = [c for c in feature_names if c not in NOMINAL]
    prep = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), numeric),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", drop="first"))]),
         NOMINAL),
    ])
    return Pipeline([("prep", prep),
                     ("clf", LogisticRegression(C=C, solver="liblinear", max_iter=1000))])
