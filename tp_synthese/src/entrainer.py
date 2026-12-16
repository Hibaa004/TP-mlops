import time
import joblib
import pandas as pd
from src.common import charger_params, construire_modele


def run(params):
    train = pd.read_csv(params["data"]["train_path"])
    X, y = train.drop(columns="cible"), train["cible"]
    algo = params["model"]["algorithm"]
    hp = params["model"]["hyperparams"].get(algo, {})
    modele = construire_modele(algo, hp)
    t0 = time.time()
    modele.fit(X, y)
    duree = time.time() - t0
    joblib.dump(modele, "models/model.joblib")
    return duree


if __name__ == "__main__":
    print(run(charger_params()))
