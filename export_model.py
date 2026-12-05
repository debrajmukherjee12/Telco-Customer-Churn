"""Train the model and export it as docs/model.json for the in-browser predictor.

Usage:  python export_model.py [CustomerChurn.csv]\nIf no file is given, CustomerChurn.csv (or the first .csv in this folder) is used.
"""
import json
import sys
from pathlib import Path

from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import train_test_split

from train import FEATURES, THRESHOLD, build_pipeline, load


def find_csv():
    if Path("CustomerChurn.csv").exists():
        return "CustomerChurn.csv"
    found = sorted(Path(".").glob("*.csv"))
    if not found:
        raise SystemExit("No CSV found. Put your churn CSV in this folder.")
    return str(found[0])


def main():
    csv = sys.argv[1] if len(sys.argv) > 1 else find_csv()
    df = load(csv)
    X, y = df[FEATURES], (df["Churn"] == "Yes").astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42)
    pipe = build_pipeline().fit(X_tr, y_tr)
    proba = pipe.predict_proba(X_te)[:, 1]
    pred = (proba >= THRESHOLD).astype(int)

    prep, clf = pipe.named_steps["prep"], pipe.named_steps["clf"]
    num = prep.named_transformers_["num"]
    names = [str(n) for n in prep.get_feature_names_out()]
    scaler, imputer = num.named_steps["scale"], num.named_steps["impute"]
    numeric = ["Monthly Charges", "Total Charges", "Tenure"]

    out = {
        "threshold": THRESHOLD,
        "intercept": float(clf.intercept_[0]),
        "coef": {n: float(c) for n, c in zip(names, clf.coef_[0])},
        "numeric": {c: {"mean": float(m), "scale": float(s), "median": float(med)}
                    for c, m, s, med in zip(numeric, scaler.mean_, scaler.scale_,
                                            imputer.statistics_)},
        "metrics": {
            "accuracy": round(accuracy_score(y_te, pred), 3),
            "recall": round(recall_score(y_te, pred), 3),
            "precision": round(precision_score(y_te, pred), 3),
            "roc_auc": round(roc_auc_score(y_te, proba), 3),
            "n_train": int(len(X_tr)), "n_test": int(len(X_te)),
        },
    }
    Path("docs").mkdir(exist_ok=True)
    Path("docs/model.json").write_text(json.dumps(out, indent=1))
    print("Wrote docs/model.json", out["metrics"])


if __name__ == "__main__":
    main()
