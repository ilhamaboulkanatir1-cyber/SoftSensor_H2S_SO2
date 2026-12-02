"""
Points de contrôle du projet Soft Sensor H2S / SO2.
Adaptation du tutoriel au procédé SRU.
"""

import sys
import numpy as np
import pandas as pd


# ============================================================
# ETAPE 1 : GENERATION DES DONNEES
# ============================================================

def etape1():
    """Vérifier la génération des données du procédé SRU."""

    from simulateurs import PROCEDES
    from config import GRAINE, PROCEDE

    # Récupérer le simulateur du procédé choisi
    simulateur = PROCEDES[PROCEDE]

    # Générer les données
    donnees = simulateur.generer(graine=GRAINE)

    X = donnees.X
    y_mesure = donnees.y_mesure

    # Vérifier les dimensions des entrées
    assert X.shape == (8000, 5), (
        f"Dimensions incorrectes pour X : {X.shape}"
    )

    # Vérifier les deux sorties du procédé SRU
    assert list(y_mesure.columns) == ["H2S", "SO2"], (
        "Les sorties H2S et SO2 sont incorrectes."
    )

    # Vérifier la période d'échantillonnage
    assert donnees.Ts_min == 1.0, (
        "La période d'échantillonnage doit être de 1 minute."
    )


# ============================================================
# ETAPE 2 : PRETRAITEMENT DES DONNEES
# ============================================================

def etape2():
    """Vérifier les fonctions de prétraitement."""

    import pretraitement as pt

    # Créer un DataFrame contenant une valeur invalide
    df = pd.DataFrame({
        "temperature": [1.0, 2.0, -9999.0, 4.0, np.nan]
    })

    # Remplacer le marqueur -9999 par NaN
    resultat = pt.marquer_invalides(df)

    assert pd.isna(resultat["temperature"].iloc[2]), (
        "Le marqueur -9999 n'a pas été remplacé."
    )

    # Vérifier que le DataFrame original reste intact
    assert df["temperature"].iloc[2] == -9999.0

    # Vérifier la détection par la règle des 3 sigma
    donnees = np.array([10.0] * 20 + [1000.0])

    masque = pt.regle_3sigma(donnees)

    assert masque[-1], (
        "La règle des 3 sigma n'a pas détecté la valeur aberrante."
    )

    # Vérifier la détection Hampel
    masque_hampel = pt.hampel(donnees)

    assert masque_hampel[-1], (
        "La méthode Hampel n'a pas détecté la valeur aberrante."
    )

    # Vérifier la réparation d'un petit trou
    df_court = pd.DataFrame({
        "temperature": [1.0, 2.0, np.nan, 4.0, 5.0]
    })

    repare = pt.reparer(df_court, longueur_max=3)

    assert not repare.isna().any().any(), (
        "Le petit trou n'a pas été réparé."
    )

    # Vérifier que les trous longs restent NaN
    df_long = pd.DataFrame({
        "temperature": [
            1.0, np.nan, np.nan, np.nan,
            np.nan, np.nan, 7.0
        ]
    })

    repare_long = pt.reparer(df_long, longueur_max=3)

    assert repare_long.isna().any().any(), (
        "Un trou long a été réparé incorrectement."
    )


# ============================================================
# ETAPE 3 : REGRESSEURS ET DECOUPAGE CHRONOLOGIQUE
# ============================================================

def etape3():
    """Vérifier les retards, l'alignement et le découpage."""

    import regresseurs as rg

    # Créer des données de test
    X = pd.DataFrame({
        "temperature": np.arange(10, dtype=float),
        "pression": np.arange(10, dtype=float) * 2
    })

    y = pd.Series(
        np.arange(10, dtype=float),
        name="H2S"
    )

    # Construire les régresseurs retardés
    R = rg.construire_regresseurs(
        X,
        {
            "temperature": [0, 2],
            "pression": [1]
        }
    )

    # Vérifier les noms des colonnes
    assert list(R.columns) == [
        "temperature(k-0)",
        "temperature(k-2)",
        "pression(k-1)"
    ]

    # Vérifier les valeurs des retards
    assert R["temperature(k-2)"].iloc[2] == 0.0
    assert R["pression(k-1)"].iloc[1] == 0.0

    # Vérifier le refus des retards négatifs
    erreur_detectee = False

    try:
        rg.construire_regresseurs(
            X,
            {"temperature": [-1]}
        )
    except ValueError:
        erreur_detectee = True

    assert erreur_detectee, (
        "Les retards négatifs doivent être refusés."
    )

    # Vérifier l'alignement
    R_aligne, y_aligne = rg.aligner(R, y)

    assert len(R_aligne) == len(y_aligne)
    assert R_aligne.notna().all().all()
    assert y_aligne.notna().all()

    # Vérifier le découpage chronologique
    index = np.arange(100)

    apprentissage, validation, controle = rg.decouper_chrono(
        index,
        0.40,
        0.13
    )

    assert len(apprentissage) == 40
    assert len(validation) == 13
    assert len(controle) == 47

    # Vérifier le respect de l'ordre temporel
    assert apprentissage[-1] < validation[0]
    assert validation[-1] < controle[0]


# ============================================================
# ETAPE 4 : MODELE LINEAIRE DE REFERENCE
# ============================================================

def etape4():
    """Vérifier le modèle linéaire par les moindres carrés."""

    from modeles import Lineaire

    # Créer des données artificielles
    X = np.array([
        [1, 2],
        [2, 1],
        [3, 4],
        [4, 2],
        [5, 3]
    ], dtype=float)

    # Définir la relation exacte entre X et y
    # y = 2 + 3*x1 - x2
    y = 2 + 3 * X[:, 0] - X[:, 1]

    # Créer et entraîner le modèle
    modele = Lineaire()
    modele.fit(X, y)

    # Vérifier les coefficients attendus
    coefficients_attendus = np.array([2, 3, -1])

    assert np.allclose(
        modele.coef,
        coefficients_attendus
    ), "Les coefficients du modèle linéaire sont incorrects."

    # Vérifier les prédictions
    predictions = modele.predict(X)

    assert np.allclose(
        predictions,
        y
    ), "Les prédictions du modèle sont incorrectes."

    # Vérifier le nombre de paramètres
    assert modele.n_parametres == 3, (
        "Le nombre de paramètres est incorrect."
    )

# ============================================================
# ETAPE 5 : RESEAU DE NEURONES MLP
# ============================================================

def etape5():
    """Vérifier que le MLP apprend une relation non linéaire."""

    from modeles import Lineaire, MLP

    # Créer une relation sinusoïdale périodique
    t = np.linspace(0, 24 * np.pi, 2400, endpoint=False)

    # Les deux entrées représentent la phase du signal
    X = np.column_stack([
        np.sin(t),
        np.cos(t)
    ])

    # La sortie est une fonction non linéaire des entrées
    y = np.sin(2 * t)

    # Découpage chronologique : apprentissage, validation et contrôle
    n = len(X)
    fin_apprentissage = int(0.60 * n)
    fin_validation = int(0.80 * n)

    X_a = X[:fin_apprentissage]
    y_a = y[:fin_apprentissage]

    X_v = X[fin_apprentissage:fin_validation]
    y_v = y[fin_apprentissage:fin_validation]

    X_c = X[fin_validation:]
    y_c = y[fin_validation:]

    # Entraîner le modèle linéaire de référence
    modele_lineaire = Lineaire()
    modele_lineaire.fit(X_a, y_a)

    # Entraîner le réseau MLP avec arrêt anticipé
    modele_mlp = MLP(
        cachees=8,
        graine=20502725
    )

    modele_mlp.fit(X_a, y_a, X_v, y_v)

    # Calculer les prédictions sur le bloc de contrôle
    prediction_lineaire = modele_lineaire.predict(X_c)
    prediction_mlp = modele_mlp.predict(X_c)

    # Calculer les erreurs RMSE
    rmse_lineaire = np.sqrt(
        np.mean((y_c - prediction_lineaire) ** 2)
    )

    rmse_mlp = np.sqrt(
        np.mean((y_c - prediction_mlp) ** 2)
    )

    # Vérifier que les résultats sont numériques et valides
    assert np.isfinite(rmse_lineaire)
    assert np.isfinite(rmse_mlp)

    # Le MLP doit faire au moins deux fois mieux que le modèle linéaire
    assert rmse_mlp <= rmse_lineaire / 2, (
        f"Le MLP ne satisfait pas le critère : "
        f"RMSE linéaire = {rmse_lineaire:.4f}, "
        f"RMSE MLP = {rmse_mlp:.4f}"
    )

    print(f"RMSE modèle linéaire : {rmse_lineaire:.4f}")
    print(f"RMSE modèle MLP      : {rmse_mlp:.4f}")
    print("Le MLP est au moins deux fois meilleur que le modèle linéaire.")

# ============================================================
# ETAPE 6 : VALIDATION DES MODELES
# ============================================================

def etape6():
    """Vérifier les métriques de validation."""

    import validation as va

    # Exemple du cours : valeurs réelles et estimations
    m = va.metriques(
        [30, 35, 40],
        [31, 33, 41]
    )

    # Vérifier la MAE
    assert round(m["MAE"], 2) == 1.33, (
        f"MAE incorrecte : {m['MAE']}"
    )

    # Vérifier la RMSE
    assert round(m["RMSE"], 2) == 1.41, (
        f"RMSE incorrecte : {m['RMSE']}"
    )

    print(f"MAE  : {m['MAE']:.2f}")
    print(f"RMSE : {m['RMSE']:.2f}")

# ============================================================
# ETAPE 7 : SUPERVISION ET DETECTION DES PANNES (CUSUM)
# ============================================================

def etape7():
    """Vérifier la détection des écarts persistants avec le CUSUM."""

    import supervision as sv

    # Créer un signal normal suivi d'un écart persistant
    z = np.r_[
        np.zeros(100),
        np.full(100, 2.0)
    ]

    # Appliquer le CUSUM bilatéral
    alarme, gp, gm = sv.cusum(
        z,
        k=1.0,
        h=20.0
    )

    # Vérifier que l'écart persistant est détecté rapidement
    assert alarme is not None and 100 <= alarme <= 125, (
        f"Alarme incorrecte : {alarme}"
    )

    # Vérifier qu'un signal normal ne déclenche aucune fausse alarme
    signal_normal = np.zeros(300)

    alarme_normale, _, _ = sv.cusum(
        signal_normal,
        k=1.0,
        h=20.0
    )

    assert alarme_normale is None, (
        f"Fausse alarme détectée à l'indice : {alarme_normale}"
    )

    print(f"Alarme détectée à l'échantillon : {alarme}")
    print("Aucune fausse alarme sur le signal normal.")

# ============================================================
# EXECUTION DES POINTS DE CONTROLE
# ============================================================

ETAPES = [
    etape1,
    etape2,
    etape3,
    etape4,
    etape5,
    etape6,
    etape7
]

if __name__ == "__main__":

    # Vérifier la présence du numéro d'étape
    if len(sys.argv) != 2:
        print("Utilisation : python verifier.py <numero_etape>")
        sys.exit(1)

    numero = int(sys.argv[1])

    # Vérifier que le numéro est valide
    if numero < 1 or numero > len(ETAPES):
        print("Numéro d'étape invalide.")
        sys.exit(1)

    # Exécuter les étapes dans l'ordre
    for i in range(numero):
        ETAPES[i]()
        print(f"Étape {i + 1} : OK")
