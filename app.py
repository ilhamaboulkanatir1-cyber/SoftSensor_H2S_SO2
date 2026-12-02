from pathlib import Path
from collections import deque
from datetime import datetime

import joblib
import numpy as np

from flask import Flask, request, jsonify


# --------------------------------------------------
# 1. Configuration de l'application
# --------------------------------------------------

app = Flask(__name__)

# Autoriser la communication entre HTML et Flask
@app.after_request
def ajouter_cors(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response

BASE_DIR = Path(__file__).resolve().parent

VARIABLES = [
    "MEA_GAS",
    "AIR_MEA",
    "AIR_MEA_2",
    "SWS_GAS_TOT",
    "AIR_SWS_TOT"
]

RETARDS = [0, 5, 7, 9]

# Historique des 10 dernieres observations
historique = deque(maxlen=10)

# Historique des 100 dernieres predictions
historique_predictions = deque(maxlen=100)

# --------------------------------------------------
# 2. Chargement des modèles entraînés
# --------------------------------------------------

chemin_h2s = BASE_DIR / "resultats" / "H2S" / "modele_mlp.joblib"
chemin_so2 = BASE_DIR / "resultats" / "SO2" / "modele_mlp.joblib"

modele_h2s = joblib.load(chemin_h2s)
modele_so2 = joblib.load(chemin_so2)

print("Modele H2S charge avec succes.")
print("Modele SO2 charge avec succes.")


# --------------------------------------------------
# 3. Construction des 20 variables retardees
# --------------------------------------------------

def construire_entree(historique):

    valeurs = []

    # Respecter exactement l'ordre utilise pendant l'entrainement
    for variable in VARIABLES:

        for retard in RETARDS:

            observation = historique[-1 - retard]

            valeurs.append(observation[variable])

    return np.array(valeurs, dtype=float).reshape(1, 20)


# --------------------------------------------------
# 4. Verification des donnees recues
# --------------------------------------------------

def verifier_donnees(donnees):

    valeurs = {}

    for variable in VARIABLES:

        if variable not in donnees:
            raise ValueError(
                f"Variable manquante : {variable}"
            )

        valeur = float(donnees[variable])

        if not np.isfinite(valeur):
            raise ValueError(
                f"Valeur invalide : {variable}"
            )

        valeurs[variable] = valeur

    return valeurs


# --------------------------------------------------
# 5. API : recevoir les donnees et predire
# --------------------------------------------------

@app.route("/api/predict", methods=["POST"])
def predire():

    try:

        donnees = request.get_json(silent=True)

        if not donnees:
            return jsonify({
                "erreur": "Aucune donnee JSON recue."
            }), 400

        valeurs = verifier_donnees(donnees)

        # Ajouter la nouvelle observation
        historique.append(valeurs)

        # Attendre 10 observations pour utiliser le retard 9
        if len(historique) < 10:

            return jsonify({
                "statut": "attente",
                "observations": len(historique),
                "necessaires": 10,
                "message": "En attente de 10 observations."
            })

        # Construire les 20 variables d'entree
        X = construire_entree(historique)

        # Predictions avec les modeles deja entraines
        prediction_h2s = float(
            np.asarray(modele_h2s.predict(X)).ravel()[0]
        )

        prediction_so2 = float(
            np.asarray(modele_so2.predict(X)).ravel()[0]
        )

            # Enregistrer les predictions avec la date et l'heure
        resultat = {
            "date": datetime.now().astimezone().isoformat(
                timespec="seconds"
            ),
            "H2S": prediction_h2s,
            "SO2": prediction_so2
        }

        historique_predictions.append(resultat)

        return jsonify({
            "statut": "succes",
            "H2S": prediction_h2s,
            "SO2": prediction_so2,
            "observations": len(historique)
        })

    except (ValueError, TypeError) as erreur:

        return jsonify({
            "erreur": str(erreur)
        }), 400

    except Exception as erreur:

        return jsonify({
            "erreur": f"Erreur de prediction : {str(erreur)}"
        }), 500


# --------------------------------------------------
# 6. API : etat du systeme
# --------------------------------------------------

@app.route("/api/status", methods=["GET"])
def statut():

    return jsonify({
        "application": "SoftSensor H2S / SO2",
        "flask": "actif",
        "modele_h2s": "charge",
        "modele_so2": "charge",
        "observations": len(historique),
        "observations_necessaires": 10
    })


# --------------------------------------------------
# 7. API : consulter l'historique des predictions
# --------------------------------------------------

@app.route("/api/history", methods=["GET"])
def obtenir_historique():

    return jsonify({
        "statut": "succes",
        "nombre": len(historique_predictions),
        "predictions": list(historique_predictions)
    })


# --------------------------------------------------
# 7. API : reinitialiser l'historique
# --------------------------------------------------

@app.route("/api/reset", methods=["POST"])
def reinitialiser():

    historique.clear()
    historique_predictions.clear()
    
    return jsonify({
        "statut": "succes",
        "message": "Historique reinitialise."
    })


# --------------------------------------------------
# 8. Demarrage du serveur
# --------------------------------------------------

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )