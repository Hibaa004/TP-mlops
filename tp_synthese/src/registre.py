import os
import mlflow
import mlflow.pyfunc
import pandas as pd
from mlflow import MlflowClient
from src.common import charger_params, preparer_tableau  # lancer depuis la racine : python -m src.registre

mlflow.set_tracking_uri(os.environ.get(
    "MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
NOM = "medicament-generique"
client = MlflowClient()

# 1. Lister les versions avec leur F1
versions = client.search_model_versions(f"name='{NOM}'")
tableau = []
for v in versions:
    f1 = client.get_run(v.run_id).data.metrics["f1"]
    tableau.append((int(v.version), f1))
    print(f"version {v.version} : F1 = {f1:.3f}")
# meilleur F1 (a egalite : la version la plus recente) -> production ;
# F1 le plus faible (reglage simplifie, qui passe le seuil) -> staging
tableau.sort(key=lambda t: (t[1], t[0]), reverse=True)
meilleure, candidate = tableau[0][0], tableau[-1][0]

# 2. Alias + description
client.set_registered_model_alias(NOM, "production", str(meilleure))
client.set_registered_model_alias(NOM, "staging", str(candidate))
client.update_model_version(NOM, str(meilleure),
                            description="Meilleur modèle (F1 maximal) validé par la règle >= seuil.")

# 3. Exemple : un médicament du fichier
df = pd.read_excel(charger_params()["data"]["raw_path"])
X, y = preparer_tableau(df)
exemple = X.iloc[[0]]


def repondre(alias):
    """Le code qui charge le modèle ne change JAMAIS : seul l'alias bouge."""
    v = client.get_model_version_by_alias(NOM, alias).version
    modele = mlflow.pyfunc.load_model(f"models:/{NOM}@{alias}")
    print(f"[{alias}] version {v} répond : {modele.predict(exemple)}  (réel : {y.iloc[0]})")


repondre("production")

# 4. Promotion puis retour arrière
print("\n--- Promotion ---")
client.set_registered_model_alias(NOM, "production", str(candidate))
repondre("production")
print("\n--- Retour arrière ---")
client.set_registered_model_alias(NOM, "production", str(meilleure))
repondre("production")
