import numpy as np
import pandas as pd


def charger_brut(chemin):
    return pd.read_excel(chemin, engine="openpyxl")


def vers_tableau_numerique(df):
    """Tableau brut -> (X numérique en float64, y entier 0/1). Utilisée partout."""
    d = df.copy()

    ppv = pd.to_numeric(d["PPV"], errors="coerce").fillna(0.0)
    ph = pd.to_numeric(d["PH"], errors="coerce").fillna(0.0)
    br = pd.to_numeric(d["PRIX_BR"], errors="coerce").fillna(0.0)
    dosage = pd.to_numeric(d["DOSAGE1"], errors="coerce")
    taux = pd.to_numeric(
        d["TAUX_REMBOURSEMENT"].astype(str).str.replace(
            "%", "", regex=False).str.strip(),
        errors="coerce",
    ).fillna(0.0)
    dci = d["DCI1"].astype(str).str.strip().str.upper()

    X = pd.DataFrame(index=d.index)
    # variables d'origine
    X["ppv"] = ppv
    X["ph"] = ph
    X["prix_br"] = br
    X["taux"] = taux
    X["dosage"] = dosage.fillna(-1.0)
    # variables construites
    X["dosage_manquant"] = dosage.isna().astype(float)
    X["ppv_nul"] = (ppv == 0).astype(float)
    X["log_ppv"] = np.log1p(ppv)
    X["ratio_ph_ppv"] = (ph / ppv.where(ppv > 0)
                         ).fillna(0.0)      # division protégée
    X["nb_pres_dci"] = dci.map(dci.value_counts()).astype(
        float)   # nb de présentations de la molécule
    X["nb_noms_dci"] = d.groupby(dci)["NOM"].transform("nunique").astype(float)
    X["ppv_relatif_dci"] = (
        ppv / ppv.groupby(dci).transform("max").where(lambda s: s > 0)).fillna(0.0)
    X["rang_prix_dci"] = ppv.groupby(dci).rank(pct=True)

    y = (d["PRINCEPS_GENERIQUE"].astype(
        str).str.strip().str.upper() == "G").astype(int)
    return X.astype(float), y
