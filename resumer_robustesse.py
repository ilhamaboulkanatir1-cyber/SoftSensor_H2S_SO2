"""
Extraction des résultats de robustesse pour H2S et SO2.
Le script regroupe les performances des 10 graines.
"""

import joblib
import pandas as pd
from pathlib import Path

# Dossier contenant les résultats de robustesse
DOSSIER = Path("resultats/robustesse")

# Liste des 10 graines utilisées
GRAINES = [
    20502725,
    20261201,
    20261202,
    20261203,
    20261204,
    20261205,
    20261206,
    20261207,
    20261208,
    20261209,
]

SORTIES = ["H2S", "SO2"]

lignes = []

# Parcourir chaque graine et chaque sortie
for graine in GRAINES:
    for sortie in SORTIES:

        fichier = DOSSIER / f"graine_{graine}" / sortie / "performances.joblib"

        if not fichier.exists():
            print(f"Fichier manquant : {fichier}")
            continue

        # Charger les performances enregistrées
        donnees = joblib.load(fichier)

        mlp = donnees["mlp"]
        lineaire = donnees["lineaire"]

        # Compter les critères validés
        verdict = donnees["verdict"]
        criteres_valides = sum(c["ok"] for c in verdict)

        lignes.append({
            "Graine": graine,
            "Sortie": sortie,
            "Neurones caches": donnees["architecture_mlp"]["neurones_caches"],
            "Parametres": donnees["architecture_mlp"]["nombre_parametres"],
            "R lineaire": lineaire["R"],
            "RMSE lineaire": lineaire["RMSE"],
            "R MLP": mlp["R"],
            "RMSE MLP": mlp["RMSE"],
            "MAE MLP": mlp["MAE"],
            "Biais MLP": mlp["biais"],
            "Rappel pics": donnees["rappel_pics"],
            "Criteres valides": criteres_valides,
            "Criteres totaux": len(verdict),
            "Acceptation": criteres_valides == len(verdict),
        })

# Créer le tableau récapitulatif
tableau = pd.DataFrame(lignes)

# Trier les résultats
tableau = tableau.sort_values(["Sortie", "Graine"])

# Enregistrer le tableau CSV
DOSSIER.mkdir(parents=True, exist_ok=True)

tableau.to_csv(
    DOSSIER / "synthese_robustesse.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n===== SYNTHESE DE ROBUSTESSE =====")
print(tableau.to_string(index=False))

print("\nFichier créé : resultats/robustesse/synthese_robustesse.csv")