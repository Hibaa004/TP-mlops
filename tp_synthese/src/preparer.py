import pandas as pd
from sklearn.model_selection import train_test_split
from src.common import charger_params, preparer_tableau


def run(params):
    d = params["data"]
    df = pd.read_excel(d["raw_path"])
    X, y = preparer_tableau(df)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=d["test_size"], random_state=d["seed"])
    X_tr.assign(cible=y_tr).to_csv(d["train_path"], index=False)
    X_te.assign(cible=y_te).to_csv(d["test_path"], index=False)
    print(f"{len(X_tr)} lignes d'entraînement et {len(X_te)} lignes de test")
    return len(X_tr), len(X_te)


if __name__ == "__main__":
    run(charger_params())
