
import pandas as pd
import numpy as np
import yaml

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import HistGradientBoostingClassifier


TRACKING_URI_DEFAUT = "http://127.0.0.1:5000"


def charger_params(chemin="params.yaml"):
    with open(chemin, encoding="utf-8") as f:
        return yaml.safe_load(f)


def preparer_tableau(df: pd.DataFrame):
    """Tableau brut -> (X numérique en float64, y). La cible ne sert qu'à construire y."""
    d = pd.DataFrame(index=df.index)
    # 4 variables d'origine (numériques ou converties)
    d["ppv"] = df["PPV"]
    d["ph"] = df["PH"]
    d["prix_br"] = df["PRIX_BR"]
    d["taux"] = df["TAUX_REMBOURSEMENT"].str.rstrip("%").astype(float)
    # dosage
    dosage = pd.to_numeric(df["DOSAGE1"], errors="coerce")
    d["dosage_manquant"] = dosage.isna().astype(float)
    d["dosage"] = dosage.fillna(0.0)
    # variables construites
    d["ratio_ph_ppv"] = (df["PH"] / df["PPV"].replace(0, np.nan)).fillna(0.0)
    d["log_ppv"] = np.log1p(df["PPV"])
    g = df.groupby("DCI1")
    d["nb_presentations_dci"] = g["CODE"].transform("count")
    d["nb_noms_dci"] = g["NOM"].transform("nunique")
    med = g["PPV"].transform("median")
    d["ppv_rel_dci"] = (df["PPV"] / med.replace(0, np.nan)).fillna(0.0)

    X = d.astype("float64")          # IMPORTANT pour la signature (double)
    y = (df["PRINCEPS_GENERIQUE"] == "G").astype("int64")
    return X, y

def construire_modele(algo: str, hp: dict):
    """Les algos sensibles à l'échelle sont dans un Pipeline avec StandardScaler :
    le scaler est ajusté sur le train uniquement (pas de fuite)."""
    if algo == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, **hp))
    if algo == "knn":
        return make_pipeline(StandardScaler(), KNeighborsClassifier(**hp))
    if algo == "tree":
        return DecisionTreeClassifier(**hp)
    if algo == "hgb":
        return HistGradientBoostingClassifier(**hp)
    raise ValueError(f"Algorithme inconnu : {algo}")