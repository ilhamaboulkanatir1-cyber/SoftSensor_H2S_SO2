"""
Étape 6 : valider sur le bloc de contrôle, jamais vu pendant la conception.
"""

import numpy as np
import pandas as pd


def metriques(y, y_est) -> dict:
    """
    Calculer les indicateurs de performance du modèle.
    y : valeurs réelles
    y_est : valeurs estimées par le modèle
    """

    y = np.asarray(y, float).ravel()
    y_est = np.asarray(y_est, float).ravel()

    # Éliminer les valeurs manquantes
    ok = ~(np.isnan(y) | np.isnan(y_est))
    y, y_est = y[ok], y_est[ok]

    # Calculer le résidu : valeur réelle - valeur estimée
    e = y - y_est

    return {
        "R": float(np.corrcoef(y, y_est)[0, 1]),
        "RMSE": float(np.sqrt(np.mean(e ** 2))),
        "MAE": float(np.mean(np.abs(e))),
        "biais": float(e.mean())
    }


def autocorrelation(e, retard: int) -> float:
    """
    Calculer l'autocorrélation du résidu.
    """

    e = np.asarray(e, float) - np.mean(e)

    return (
        float(np.sum(e[:-retard] * e[retard:]) / np.sum(e ** 2))
        if retard else 1.0
    )


def rappel_pics(y, y_est, quantile=0.95, tolerance=3) -> float:
    """
    Calculer la proportion des pics réels (top 5 %)
    également signalés par l'estimation, à ± tolerance près.
    """

    y, y_est = np.asarray(y, float), np.asarray(y_est, float)

    seuil = np.quantile(y, quantile)

    signale = np.convolve(
        y_est > seuil,
        np.ones(2 * tolerance + 1),
        mode="same"
    ) > 0

    return float(np.mean(signale[y > seuil]))


def verdict(m: dict, m_ref: dict, sigma_y: float,
            crit: dict, nom_ref: str = "linéaire") -> pd.DataFrame:
    """
    Construire le tableau des critères et des verdicts.
    """

    lignes = [
        (
            "R sur le bloc de contrôle",
            m["R"],
            f">= {crit['R_min']}",
            m["R"] >= crit["R_min"]
        ),
        (
            "RMSE",
            m["RMSE"],
            f"<= {crit['RMSE_max']}",
            m["RMSE"] <= crit["RMSE_max"]
        ),
        (
            f"Gain RMSE vs {nom_ref}",
            m_ref["RMSE"] / m["RMSE"],
            f">= {crit['gain_min']}",
            m_ref["RMSE"] / m["RMSE"] >= crit["gain_min"]
        ),
        (
            "|biais| / écart-type de y",
            abs(m["biais"]) / sigma_y,
            f"<= {crit['biais_max']}",
            abs(m["biais"]) / sigma_y <= crit["biais_max"]
        ),
    ]

    return pd.DataFrame(
        lignes,
        columns=["critere", "valeur", "exigence", "ok"]
    )
