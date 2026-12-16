import pandas as pd

CHEMIN = "data/brut/medicaments_cnops.xlsx"

df = pd.read_excel(CHEMIN, engine="openpyxl")

print("Dimensions :", df.shape)
print("Colonnes :", list(df.columns))
print("\nValeurs manquantes :\n", df.isna().sum())
print("\nCible :\n", df["PRINCEPS_GENERIQUE"].value_counts())
print("\nTaux de remboursement :\n", df["TAUX_REMBOURSEMENT"].value_counts())
print("\nPPV :\n", df["PPV"].describe())
print("\nNombre de molécules (DCI1) :", df["DCI1"].nunique())
print("\nPPV = 0 :", (df.PPV == 0).sum(), "| PH = 0 :", (df.PH == 0).sum())