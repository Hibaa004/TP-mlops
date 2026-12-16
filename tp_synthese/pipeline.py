
import os
import sys
import joblib
import pandas as pd
import mlflow
import mlflow.sklearn

from mlflow.models import infer_signature

from src import evaluer, entrainer, preparer
from src.common import charger_params

NOM_MODELE = "medicament-generique"


def main():
    params = charger_params()
    algo = params["model"]["algorithm"]
    seuil = params["validation"]["min_f1"]          # JAMAIS écrit en dur

    mlflow.set_tracking_uri(
        os.environ.get(
            "MLFLOW_TRACKING_URI",
            "http://127.0.0.1:5000"
        )
    )
    mlflow.set_experiment("medicaments-pipeline")

    with mlflow.start_run(run_name=f"pipeline-{algo}"):
        with mlflow.start_run(run_name="1-preparer", nested=True):
            n_tr, n_te = preparer.run(params)
            mlflow.log_params({"n_train": n_tr, "n_test": n_te})
        with mlflow.start_run(run_name="2-entrainer", nested=True):
            duree = entrainer.run(params)
            mlflow.log_param("algorithme", algo)
            mlflow.log_metric("duree_entrainement_s", duree)
        with mlflow.start_run(run_name="3-evaluer", nested=True):
            m = evaluer.run(params)
            mlflow.log_metrics(m)

        # journalisation sur le run parent
        mlflow.log_params({"algorithme": algo, "seuil_f1": seuil,
                           "test_size": params["data"]["test_size"],
                           "seed": params["data"]["seed"]})
        mlflow.log_params({f"hp_{k}": v for k, v in
                           params["model"]["hyperparams"].get(algo, {}).items()})
        mlflow.log_metrics(m)
        mlflow.log_artifact("reports/confusion_matrix.png")
        mlflow.log_artifact("reports/metrics.json")

        if m["f1"] >= seuil:
            mlflow.set_tag("validation", "accepte")
            modele = joblib.load("models/model.joblib")
            X_tr = pd.read_csv(params["data"]["train_path"]).drop(
                columns="cible")
            X_tr = X_tr.astype("float64")
            signature = infer_signature(X_tr, modele.predict(X_tr))

            mlflow.sklearn.log_model(
                sk_model=modele,
                name="model",
                signature=signature,
                input_example=X_tr.head(3),
                registered_model_name=NOM_MODELE,
                skops_trusted_types=[
                    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"
                ]
            )

            print(f"ACCEPTE : F1={m['f1']:.3f} >= {seuil}. Modèle enregistré.")
        else:
            mlflow.set_tag("validation", "refuse")
            print(f"REFUSE : F1={m['f1']:.3f} < {seuil}. Rien au registre.")
            sys.exit(1)       # le with ferme le run en FAILED


if __name__ == "__main__":
    main()
