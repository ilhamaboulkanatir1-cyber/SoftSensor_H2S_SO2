"""
Étape 7 : supervision du capteur logiciel.
Détection des pannes de l'analyseur avec CUSUM.
"""

import numpy as np


# ============================================================
# 1. CUSUM BILATERAL
# ============================================================

def cusum(z, k=1.0, h=30.0):
    """
    Détecter les écarts persistants avec le CUSUM bilatéral.

    Retourne :
    - indice de la première alarme
    - cumul positif
    - cumul négatif
    """

    gp = gm = 0.0

    G = np.zeros((len(z), 2))

    alarme = None

    for i, v in enumerate(np.asarray(z, float)):

        if not np.isnan(v):

            gp = max(0.0, gp + v - k)

            gm = max(0.0, gm - v - k)

        G[i] = gp, gm

        if alarme is None and max(gp, gm) > h:

            alarme = i

    return alarme, G[:, 0], G[:, 1]


# ============================================================
# 2. CALIBRATION DU CUSUM
# ============================================================

def calibrer(
    residu_val,
    k=1.0,
    marge=2.5,
    z_max=3.0
):
    """
    Calibrer le CUSUM sur le bloc de validation.
    Utiliser la médiane et la MAD pour résister aux pics.
    """

    e = np.asarray(residu_val, dtype=float)

    # Éliminer les valeurs non finies
    e = e[np.isfinite(e)]

    if len(e) == 0:
        raise ValueError(
            "Impossible de calibrer : aucun résidu valide."
        )

    # Calculer la médiane
    mu = float(np.median(e))

    # Calculer l'écart absolu médian
    sigma = float(
        1.4826 * np.median(np.abs(e - mu))
    )

    # Utiliser l'écart-type si la MAD est nulle
    if sigma <= 1e-8:
        sigma = float(np.std(e))

    # Éviter toute division par zéro
    sigma = max(sigma, 1e-8)

    # Normaliser et limiter les résidus
    z = np.clip(
        (e - mu) / sigma,
        -z_max,
        z_max
    )

    # Calibrer le seuil du CUSUM
    _, gp, gm = cusum(z, k, h=np.inf)

    h = max(
        marge * float(max(gp.max(), gm.max())),
        20.0
    )

    return {
        "mu": mu,
        "sigma": sigma,
        "k": k,
        "h": h,
        "z_max": z_max
    }

# ============================================================
# 3. RESIDU REDUIT
# ============================================================

def residu_reduit(y_analyseur, y_soft, p):
    """
    Normaliser l'écart entre l'analyseur et le Soft Sensor.
    """

    return np.clip(
        (
            np.asarray(y_analyseur, float)
            - y_soft
            - p["mu"]
        ) / p["sigma"],
        -p["z_max"],
        p["z_max"]
    )


# ============================================================
# 4. DETECTION D'UN ANALYSEUR GELE
# ============================================================

def detecter_gel(y, n_gel=15):
    """
    Détecter une même valeur répétée 15 fois consécutivement.
    """

    y = np.asarray(y, float)

    compte = 0

    for i in range(1, len(y)):

        compte = (
            compte + 1
            if y[i] == y[i - 1]
            else 0
        )

        if compte >= n_gel:

            return i

    return None


# ============================================================
# 5. INJECTION DES DEFAUTS
# ============================================================

def injecter_defaut(
    y,
    type_defaut,
    debut,
    duree,
    amplitude=0.0
):
    """
    Simuler les pannes de l'analyseur pour tester le superviseur.
    """

    sortie = np.asarray(y, float).copy()

    fin = min(debut + duree, len(sortie))

    if type_defaut == "maintenance":

        sortie[debut:fin] = np.nan

    elif type_defaut == "biais":

        sortie[debut:fin] += amplitude

    elif type_defaut == "derive":

        sortie[debut:fin] += (
            amplitude * np.linspace(0, 1, fin - debut)
        )

    elif type_defaut == "gel":

        sortie[debut:fin] = sortie[debut]

    return sortie


# ============================================================
# 6. SUPERVISEUR
# ============================================================

def superviser(y_analyseur, y_soft, p):
    """
    Choisir à chaque instant la valeur à publier :

    - Analyseur si la mesure est normale.
    - Soft Sensor si l'analyseur est absent ou suspect.
    """

    y_analyseur = np.asarray(y_analyseur, float)

    # Détection des défauts
    i_cusum, _, _ = cusum(
        residu_reduit(y_analyseur, y_soft, p),
        p["k"],
        p["h"]
    )

    i_gel = detecter_gel(y_analyseur)

    candidats = [
        i for i in (i_cusum, i_gel)
        if i is not None
    ]

    alarme = min(candidats) if candidats else None

    # Valeurs publiées initialement depuis l'analyseur
    valeur = y_analyseur.copy()

    source = np.full(
        len(y_analyseur),
        "analyseur",
        dtype=object
    )

    # Détecter les valeurs absentes
    absent = np.isnan(y_analyseur)

    # Détecter une panne persistante
    defaut = np.zeros(len(y_analyseur), bool)

    if alarme is not None:

        defaut[alarme:] = True

    # Détecter un pic isolé
    with np.errstate(invalid="ignore"):

        pic = (
            np.abs(y_analyseur - y_soft - p["mu"])
            > p.get("z_pic", 8.0) * p["sigma"]
        )

    # Décider quelle source utiliser
    bascule = absent | defaut | pic

    valeur[bascule] = y_soft[bascule]

    source[bascule] = "logiciel"

    cause = (
        None
        if alarme is None
        else ("gel" if alarme == i_gel else "cusum")
    )

    return {
        "valeur": valeur,
        "source": source,
        "alarme": alarme,
        "cause": cause
    }