"""Train the engagement model.

Usage:
  python train.py                      # uses data/online_gaming_behavior_dataset.csv if present, else synthetic
  python train.py --data path/to.csv   # any CSV with the Kaggle schema
"""
import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split

from src.data import CATEGORICAL, LEVELS, NUMERIC, TARGET, load_data
from src.model import baseline, random_forest

ROOT = Path(__file__).resolve().parent
REPORTS, MODELS = ROOT / "reports", ROOT / "models"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=None)
    args = ap.parse_args()
    REPORTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)

    df, source = load_data(args.data)
    print(f"Training on {source}: {len(df):,} players")
    X, y = df[NUMERIC + CATEGORICAL], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    results = {"data_source": source}
    for name, model in {"logistic_regression": baseline(), "random_forest": random_forest()}.items():
        model.fit(X_tr, y_tr)
        pred = model.predict(X_te)
        results[name] = {
            "accuracy": round(accuracy_score(y_te, pred), 3),
            "macro_f1": round(f1_score(y_te, pred, average="macro"), 3),
        }
    rf = model
    print(json.dumps(results, indent=2))
    print(classification_report(y_te, rf.predict(X_te), labels=LEVELS))
    (REPORTS / "metrics.json").write_text(json.dumps(results, indent=2))

    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_predictions(y_te, rf.predict(X_te), labels=LEVELS, ax=ax, colorbar=False)
    ax.set_title("Random forest: test confusion matrix")
    fig.tight_layout()
    fig.savefig(REPORTS / "confusion_matrix.png", dpi=120)

    sample = X_te.sample(3000, random_state=0)
    imp = permutation_importance(rf, sample, y_te.loc[sample.index], n_repeats=5, random_state=0, n_jobs=-1)
    s = pd.Series(imp.importances_mean, index=sample.columns).sort_values()
    fig, ax = plt.subplots(figsize=(5.5, 4))
    s.plot.barh(ax=ax, color="#3b6fb6")
    ax.set_title("Permutation importance (drop in accuracy)")
    fig.tight_layout()
    fig.savefig(REPORTS / "feature_importance.png", dpi=120)

    joblib.dump(rf, MODELS / "engagement_model.joblib")


if __name__ == "__main__":
    main()
