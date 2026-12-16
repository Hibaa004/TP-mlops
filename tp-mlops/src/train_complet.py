
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    ConfusionMatrixDisplay
)
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
import sys
import json
import subprocess
import os

import mlflow
import mlflow.sklearn
import pandas as pd

import matplotlib
matplotlib.use("Agg")


# Récupérer les paramètres depuis la ligne de commande
n_estimators = int(sys.argv[1])
max_depth = int(sys.argv[2])

# Créer le dossier reports s'il n'existe pas
os.makedirs("reports", exist_ok=True)

# Configurer MLflow
mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("tp3-registre")

# Charger les données
df = pd.read_csv("data/transactions.csv")
X = df.drop(columns="fraude")
y = df["fraude"]

# Séparer les données d'entraînement et de test
Xtr, Xte, ytr, yte = train_test_split(
    X, y,
    test_size=0.25,
    random_state=42
)

# Entraîner et enregistrer le modèle
with mlflow.start_run(
    run_name=f"rf-{n_estimators}-{max_depth}"
):
    m = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=42
    ).fit(Xtr, ytr)

    pred = m.predict(Xte)
    proba = m.predict_proba(Xte)[:, 1]

    # Enregistrer les paramètres
    mlflow.log_params({
        "n_estimators": n_estimators,
        "max_depth": max_depth
    })

    # Calculer et enregistrer les métriques
    mlflow.log_metrics({
        "f1": f1_score(yte, pred, zero_division=0),
        "precision": precision_score(yte, pred, zero_division=0),
        "recall": recall_score(yte, pred, zero_division=0),
        "roc_auc": roc_auc_score(yte, proba)
    })

    # Ajouter des informations de traçabilité
    commit = subprocess.getoutput(
        "git rev-parse --short HEAD"
    )

    mlflow.set_tags({
        "auteur": "Hiba Kaaouach",
        "commit": commit,
        "jeu_de_donnees": "transactions v1"
    })

    # Artefact 1 : matrice de confusion
    ConfusionMatrixDisplay.from_predictions(yte, pred)
    plt.savefig(
        "reports/confusion.png",
        dpi=110,
        bbox_inches="tight"
    )
    plt.close()
    mlflow.log_artifact("reports/confusion.png")

    # Artefact 2 : importance des variables
    imp = dict(zip(
        X.columns,
        m.feature_importances_.round(4)
    ))

    with open("reports/importances.json", "w", encoding="utf-8") as f:
        json.dump(imp, f, indent=2, ensure_ascii=False)

    mlflow.log_artifact("reports/importances.json")

    # Enregistrer le modèle dans MLflow

    mlflow.sklearn.log_model(
        sk_model=m,
        name="model",
        input_example=Xte.head(3),
        serialization_format="pickle"
    )

    print("F1 =", round(f1_score(yte, pred, zero_division=0), 4))
    print("Run MLflow :", mlflow.active_run().info.run_id)
