# ===== src\comparaison.py =====
import os
import time

import mlflow
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, precision_score, recall_score

from src.common import preparer_tableau, construire_modele

# --- Connexion au serveur MLflow et choix de l'expérience ---
mlflow.set_tracking_uri(os.environ.get(
    "MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
mlflow.set_experiment("medicaments-exploration")

# --- Données : lecture, variables, découpage 75 % / 25 % ---
# adaptez le nom du fichier
df = pd.read_excel("data/brut/medicaments_cnops.xlsx")
X, y = preparer_tableau(df)
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.25, random_state=42)

# --- Les 4 algorithmes à comparer ---
candidats = {
    "logreg": {"C": 1.0},
    "knn": {"n_neighbors": 5},
    "tree": {"max_depth": 8, "random_state": 42},
    "hgb": {"max_iter": 200, "random_state": 42},
}

# --- Un run MLflow par algorithme ---
for algo, hp in candidats.items():
    with mlflow.start_run(run_name=f"comparaison-{algo}"):
        modele = construire_modele(algo, hp)
        t0 = time.time()
        modele.fit(X_tr, y_tr)
        duree = time.time() - t0
        pred = modele.predict(X_te)

        mlflow.log_params(
            {"algorithme": algo, "nb_variables": X.shape[1], **hp})
        mlflow.log_metrics({
            "f1": f1_score(y_te, pred, pos_label=1),
            "precision": precision_score(y_te, pred, pos_label=1),
            "recall": recall_score(y_te, pred, pos_label=1),
            "duree_entrainement_s": duree,
        })
        mlflow.set_tags({"dataset": "medicaments_cnops",
                         "source": "data.gov.ma"})
        print(f"{algo:8s} F1={f1_score(y_te, pred):.3f}  duree={duree:.2f}s")
