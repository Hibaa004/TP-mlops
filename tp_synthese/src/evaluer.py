from src.common import charger_params
from sklearn.metrics import (f1_score, precision_score, recall_score,
                             ConfusionMatrixDisplay)
import pandas as pd
import matplotlib.pyplot as plt
import json
import joblib
import matplotlib
matplotlib.use("Agg")                      # pas de fenêtre graphique


def run(params):
    test = pd.read_csv(params["data"]["test_path"])
    X, y = test.drop(columns="cible"), test["cible"]
    modele = joblib.load("models/model.joblib")
    pred = modele.predict(X)
    m = {"f1": f1_score(y, pred, pos_label=1),
         "precision": precision_score(y, pred, pos_label=1),
         "recall": recall_score(y, pred, pos_label=1)}
    with open("reports/metrics.json", "w") as f:
        json.dump(m, f, indent=2)
    ConfusionMatrixDisplay.from_predictions(
        y, pred, display_labels=["princeps", "générique"])
    plt.savefig("reports/confusion_matrix.png", dpi=120, bbox_inches="tight")
    plt.close()
    return m


if __name__ == "__main__":
    print(run(charger_params()))
