# Fiche modele - detection-fraude (foret du TP 3)
## Usage prevu
Signaler une transaction pour verification humaine. Le client recoit une raison et un contrefactuel.
## Usages exclus
Blocage definitif sans revue humaine (loi 09-08, art. 11). Octroi de credit.
## Donnees
transactions.csv, 5 000 lignes, 11,4 % de fraudes, version DVC du TP 4.
Version effectivement utilisee : md5 21e203794a21e494f757ce4d886c6265 (commit "pipeline DVC
complet", tag v3), dans laquelle tous les montants valent 1,3 fois ceux de la version v1
(md5 cf9f6f86c141e7df32c61715c493483f) utilisee par le cours.
## Performances (test, 1 250 transactions)
F1 0.8636 - precision 0.8769 - rappel 0.8507.
## Explicabilite
SHAP (TreeExplainer) par decision ; graphiques globaux journalises dans MLflow.
Variables les plus influentes : montant, puis anciennete, nuit, freq_24h.
## Equite (groupe A/B fictif du TP)
Fausses alertes : A 1,08 % ; B 2,13 %. Variable proxy identifiee : anciennete.
## Alternatives interpretables mesurees
Logistique + log(montant) : F1 0.8593. EBM : F1 0.8538.
## Limites connues
- Echelle des montants : le modele a appris sur des montants multiplies par 1,3 (donnees v2).
  Pour Mme Benali (1 800 MAD, nuit, 30 mois) il donne P(fraude) = 0.674 ; le meme modele
  entraine sur v1 donne 0.890. Toute prediction depend donc de la version exacte des donnees.
- Sensibilite au montant non monotone : P(fraude) de Mme Benali vaut 0.717 a 1 500 MAD,
  0.634 a 1 700 MAD et 0.860 a 2 000 MAD. Une hausse du montant peut faire baisser le risque.
- Explications locales instables avec LIME : la contribution de l'anciennete change de signe
  selon la graine (500 voisins) et celle de freq_24h aussi (2 000 voisins). Seules les
  contributions du montant et de la nuit sont communicables au client.
- Equite : un client honnete du groupe B a deux fois plus de risque d'etre bloque a tort
  (2,13 % contre 1,08 %) alors que le modele ne voit pas le groupe ; l'anciennete sert de
  variable proxy.
- Une variable connue apres la decision (ex. statut_enquete) ferait monter le F1 a 0.9323 :
  toute nouvelle colonne doit passer le garde-fou d'explicabilite (src/flow_xai.py).
- Pas d'export autonome du modele de la plateforme H2O ; seule la foret scikit-learn est
  decrite ici.
- Donnees de 5 000 transactions seulement : faible effectif pour les sous-groupes
  (clients tres recents, montants > 10 000 MAD).
## Revue
Auteurs : Hiba KAAOUACH, Oumaima BOUMAZOUED - revue prevue dans 6 mois.
