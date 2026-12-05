"""Train the churn model and save it to model/churn_model.joblib.

Usage:  python train.py [path/to/CustomerChurn.csv]
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

THRESHOLD = 0.3  # low threshold -> prioritise recall (missing a churner costs more)

NUMERIC = ["Monthly Charges", "Total Charges", "Tenure"]
BINARY = ["Senior Citizen", "Partner", "Dependents", "Multiple Lines",
          "Online Security", "Online Backup", "Device Protection",
          "Tech Support", "Streaming TV", "Streaming Movies", "Paperless Billing"]
INTERNET = ["Internet Service"]
CONTRACT = ["Contract"]
PAYMENT = ["Payment Method"]
FEATURES = NUMERIC + BINARY + INTERNET + CONTRACT + PAYMENT


def load(path):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    df = df.drop(columns=[c for c in ["LoyaltyID", "Customer ID", "Phone Service"]
                          if c in df.columns])
    df["Total Charges"] = pd.to_numeric(
        df["Total Charges"].replace(r"^\s*$", np.nan, regex=True), errors="coerce")
    # case-insensitive: "No phone service" / "No internet service" -> "No"
    df = df.replace(r"(?i)^no (phone|internet) service$", "No", regex=True)
    return df


def build_pipeline():
    prep = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), NUMERIC),
        ("bin", OrdinalEncoder(categories=[["No", "Yes"]] * len(BINARY)), BINARY),
        ("net", OneHotEncoder(categories=[["DSL", "Fiber optic", "No"]],
                              drop=["No"], sparse_output=False), INTERNET),
        ("contract", OrdinalEncoder(
            categories=[["Month-to-month", "One year", "Two year"]]), CONTRACT),
        ("pay", OneHotEncoder(
            categories=[["Bank transfer (automatic)", "Credit card (automatic)",
                         "Electronic check", "Mailed check"]],
            drop="first", sparse_output=False), PAYMENT),
    ])
    return Pipeline([("prep", prep), ("clf", LogisticRegression(max_iter=2000))])


def main():
    csv = sys.argv[1] if len(sys.argv) > 1 else "CustomerChurn.csv"
    df = load(csv)
    X, y = df[FEATURES], (df["Churn"] == "Yes").astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42)

    pipe = build_pipeline().fit(X_tr, y_tr)
    proba = pipe.predict_proba(X_te)[:, 1]
    pred = (proba >= THRESHOLD).astype(int)
    metrics = {
        "accuracy": round(accuracy_score(y_te, pred), 3),
        "recall": round(recall_score(y_te, pred), 3),
        "precision": round(precision_score(y_te, pred), 3),
        "roc_auc": round(roc_auc_score(y_te, proba), 3),
        "threshold": THRESHOLD,
        "n_train": int(len(X_tr)),
        "n_test": int(len(X_te)),
    }
    print(metrics)
    print(confusion_matrix(y_te, pred))

    Path("model").mkdir(exist_ok=True)
    joblib.dump({"pipeline": pipe, "threshold": THRESHOLD, "metrics": metrics},
                "model/churn_model.joblib")
    print("Saved model/churn_model.joblib")


if __name__ == "__main__":
    main()
