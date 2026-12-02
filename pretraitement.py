"""
Étape 2 : Nettoyage de l'historique.
Valeurs invalides, valeurs aberrantes et trous.
"""

import numpy as np
import pandas as pd

# Code utilisé pour représenter une valeur invalide
TAG_INVALIDE = -9999.0

# Facteur de correction de la MAD
K_MAD = 1.4826


def marquer_invalides(df, tag=TAG_INVALIDE):
    """
    Remplacer les valeurs invalides par NaN.
    Le DataFrame original reste intact.
    """
    return df.astype(float).replace(tag, np.nan)


def regle_3sigma(x, k=3.0):
    """
    Détecter les valeurs aberrantes avec la règle des 3 sigma.
    """
    x = np.asarray(x, float)

    return np.abs(x - np.nanmean(x)) > k * np.nanstd(x)


def hampel(x, k=3.0):
    """
    Détection robuste avec la médiane et la MAD.
    """
    x = np.asarray(x, float)

    med = np.nanmedian(x)

    mad = K_MAD * np.nanmedian(np.abs(x - med))

    return np.abs(x - med) > k * max(mad, 1e-12)


def hampel_glissant(x, fenetre=41, k=6.0):
    """
    Détecteur de Hampel avec une fenêtre glissante.
    """
    s = pd.Series(np.asarray(x, float))

    med = s.rolling(
        fenetre,
        center=True,
        min_periods=5
    ).median()

    ecart = (s - med).abs()

    mad = K_MAD * ecart.rolling(
        fenetre,
        center=True,
        min_periods=5
    ).median()

    plancher = 0.5 * K_MAD * np.nanmedian(
        np.abs(s - s.median())
    )

    return (
        ecart > k * np.maximum(mad, max(plancher, 1e-12))
    ).to_numpy()


def reparer(df, longueur_max=3):
    """
    Interpoler les petits trous.
    Les trous longs restent NaN.
    """
    sortie = df.copy()

    for col in sortie.columns:

        manque = sortie[col].isna()

        bloc = (manque != manque.shift()).cumsum()

        taille = manque.groupby(bloc).transform("sum")

        interp = sortie[col].interpolate(limit_area="inside")

        court = manque & (taille <= longueur_max)

        sortie.loc[court, col] = interp[court]

    return sortie


def nettoyer(df):
    """
    Chaîne complète de nettoyage :
    1. Remplacer les valeurs invalides.
    2. Détecter les valeurs aberrantes.
    3. Réparer les petits trous.
    """

    propre = marquer_invalides(df)

    for col in propre.columns:

        propre.loc[hampel_glissant(propre[col]), col] = np.nan

    return reparer(propre)


def score_detection(detecte, vrai):
    """
    Calculer la précision et le rappel du détecteur.
    Utilisé uniquement pour l'évaluation.
    """

    detecte = np.asarray(detecte, bool)
    vrai = np.asarray(vrai, bool)

    vp = int((detecte & vrai).sum())

    return {
        "precision": vp / max(detecte.sum(), 1),
        "rappel": vp / max(vrai.sum(), 1),
        "signales": int(detecte.sum())
    }