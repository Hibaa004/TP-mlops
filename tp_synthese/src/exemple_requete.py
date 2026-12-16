import json
from donnees import charger_brut, vers_tableau_numerique

df = charger_brut("data/brut/ref-des-medicaments-cnops-2014.xlsx")
X, y = vers_tableau_numerique(df)
g = X[y == 1].iloc[[0]]
p = X[y == 0].iloc[[0]]
lignes = [g.iloc[0].tolist(), p.iloc[0].tolist()]
corps = {"dataframe_split": {"columns": list(X.columns), "data": lignes}}
json.dump(corps, open("requete_valide.json", "w"))
# requête invalide : une colonne manquante
corps["dataframe_split"]["columns"] = list(X.columns)[:-1]
corps["dataframe_split"]["data"] = [l[:-1] for l in lignes]
json.dump(corps, open("requete_invalide.json", "w"))
print("Fichiers crees")
