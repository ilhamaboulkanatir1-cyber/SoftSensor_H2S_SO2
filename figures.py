"""
Fonctions de visualisation du projet Soft Sensor H2S / SO2.
"""

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import probplot


def barres_correlation(correlations, chemin, titre):
    """Tracer les corrélations des régresseurs avec la sortie."""

    plt.figure(figsize=(12, 6))

    correlations.sort_values().plot(kind="barh")

    plt.title(titre)
    plt.xlabel("Corrélation absolue")
    plt.ylabel("Régresseurs")
    plt.tight_layout()

    plt.savefig(chemin, dpi=150)
    plt.close()

def comparaison_detecteurs(tableau, chemin):
    """
    Comparer les détecteurs d'anomalies selon
    leur précision et leur rappel.
    """

    noms = tableau["Detecteur"]

    positions = np.arange(len(noms))
    largeur = 0.35

    plt.figure(figsize=(10, 6))

    plt.bar(
        positions - largeur / 2,
        tableau["Precision"],
        largeur,
        label="Précision"
    )

    plt.bar(
        positions + largeur / 2,
        tableau["Rappel"],
        largeur,
        label="Rappel"
    )

    plt.xticks(positions, noms)

    plt.ylim(0, 1.1)
    plt.xlabel("Détecteurs")
    plt.ylabel("Score")
    plt.title("Comparaison des détecteurs d'anomalies")

    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(chemin, dpi=150)
    plt.close()

def historique_brut_annote(
    signal,
    masque_anomalies,
    evenements_reels,
    Ts_min,
    unite,
    nom_variable,
    chemin
):
    """
    Tracer l'historique brut avec les anomalies injectées
    et les événements réels à conserver.
    """

    temps = np.arange(len(signal)) * Ts_min

    plt.figure(figsize=(14, 6))

    # Tracer le signal brut sans supprimer les anomalies
    plt.plot(
        temps,
        signal,
        label="Signal brut",
        linewidth=0.8
    )

    # Repérer les anomalies injectées
    indices_anomalies = np.where(masque_anomalies)[0]

    plt.scatter(
        temps[indices_anomalies],
        signal[indices_anomalies],
        color="red",
        marker="x",
        label="Anomalies injectées",
        zorder=3
    )

    # Repérer les événements réels à conserver
    if np.any(evenements_reels):
        plt.fill_between(
            temps,
            np.nanmin(signal),
            np.nanmax(signal),
            where=evenements_reels,
            alpha=0.2,
            label="Événements réels"
        )

    plt.xlabel("Temps (min)")
    plt.ylabel(f"{nom_variable} ({unite})")
    plt.title(f"Historique brut annoté - {nom_variable}")

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(chemin, dpi=150)
    plt.close()


def courbe_apprentissage(courbe, meilleure_epoque, chemin):
    """Tracer l'évolution de l'erreur pendant l'apprentissage."""

    plt.figure(figsize=(9, 5))

    plt.plot(courbe, label="Erreur de validation")

    plt.axvline(
        meilleure_epoque - 1,
        linestyle="--",
        label="Meilleure époque"
    )

    plt.xlabel("Époque")
    plt.ylabel("Erreur quadratique")
    plt.title("Apprentissage du réseau MLP")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(chemin, dpi=150)
    plt.close()


def comparaison_architectures(tableau, chemin):
    """
    Comparer les architectures MLP selon leur RMSE de validation.
    L'architecture retenue est celle qui minimise cette erreur.
    """

    plt.figure(figsize=(10, 6))

    plt.bar(
        tableau["Neurones caches"].astype(str),
        tableau["RMSE validation"]
    )

    # Identifier la meilleure architecture
    meilleur_indice = tableau["RMSE validation"].idxmin()

    meilleur_nombre = tableau.loc[
        meilleur_indice,
        "Neurones caches"
    ]

    meilleure_erreur = tableau.loc[
        meilleur_indice,
        "RMSE validation"
    ]

    plt.axhline(
        meilleure_erreur,
        linestyle="--",
        label=f"Meilleur RMSE : {meilleure_erreur:.4f}"
    )

    plt.xlabel("Nombre de neurones cachés")
    plt.ylabel("RMSE sur la validation")
    plt.title("Comparaison des architectures du réseau MLP")

    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(chemin, dpi=150)
    plt.close()


def suivi(verite, predictions, Ts_min, unite, sortie, chemin):
    """Comparer la sortie vraie avec les prédictions des modèles."""

    temps = np.arange(len(verite)) * Ts_min / 60

    plt.figure(figsize=(14, 6))

    plt.plot(
        temps,
        verite,
        label="Valeur vraie",
        linewidth=1.5
    )

    for nom, prediction in predictions.items():
        plt.plot(
            temps,
            prediction,
            label=nom,
            alpha=0.8
        )

    plt.xlabel("Temps (heures)")
    plt.ylabel(f"{sortie} ({unite})")
    plt.title(f"Suivi de la sortie {sortie}")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(chemin, dpi=150)
    plt.close()


def quatre_plot(residus, Ts_min, unite, chemin):
    """Tracer les quatre graphiques de diagnostic des résidus."""

    residus = np.asarray(residus, dtype=float)
    residus = residus[np.isfinite(residus)]

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    # 1. Evolution des résidus
    axes[0, 0].plot(
        np.arange(len(residus)) * Ts_min,
        residus
    )

    axes[0, 0].axhline(0, linestyle="--")
    axes[0, 0].set_title("Séquence des résidus")
    axes[0, 0].set_xlabel("Temps (minutes)")
    axes[0, 0].set_ylabel(f"Résidu ({unite})")
    axes[0, 0].grid(True)

    # 2. Autocorrélation au retard 1
    if len(residus) > 1:
        axes[0, 1].scatter(
            residus[:-1],
            residus[1:],
            alpha=0.5
        )

    axes[0, 1].set_title("Résidus au retard 1")
    axes[0, 1].set_xlabel(f"Résidu(k) ({unite})")
    axes[0, 1].set_ylabel(f"Résidu(k+1) ({unite})")
    axes[0, 1].grid(True)

    # 3. Histogramme des résidus
    axes[1, 0].hist(
        residus,
        bins=30,
        density=True
    )

    axes[1, 0].set_title("Histogramme des résidus")
    axes[1, 0].set_xlabel(f"Résidu ({unite})")
    axes[1, 0].set_ylabel("Densité")
    axes[1, 0].grid(True)

    # 4. Droite de Henry
    probplot(
        residus,
        dist="norm",
        plot=axes[1, 1]
    )

    axes[1, 1].set_title("Droite de Henry")
    axes[1, 1].grid(True)

    fig.suptitle("Diagnostic des résidus", fontsize=14)
    fig.tight_layout()

    plt.savefig(chemin, dpi=150)
    plt.close()

def supervision_defauts(
    y_analyseur,
    y_soft,
    resultats_defauts,
    debut,
    duree,
    Ts_min,
    unite,
    sortie,
    chemin
):
    """
    Tracer le comportement du superviseur pour les quatre défauts.
    Comparer l'analyseur, le Soft Sensor et la valeur publiée.
    """

    types_defauts = [
        "maintenance",
        "biais",
        "derive",
        "gel"
    ]

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    temps = np.arange(len(y_analyseur)) * Ts_min

    for ax, type_defaut in zip(axes.flat, types_defauts):

        resultat = resultats_defauts[type_defaut]

        ax.plot(
            temps,
            resultat["analyseur"],
            label="Analyseur",
            linewidth=1
        )

        ax.plot(
            temps,
            y_soft,
            label="Soft Sensor",
            linestyle="--"
        )

        ax.plot(
            temps,
            resultat["valeur"],
            label="Valeur publiée",
            linewidth=1.5
        )

        ax.axvline(
            debut * Ts_min,
            color="red",
            linestyle=":",
            label="Début du défaut"
        )

        ax.axvline(
            (debut + duree) * Ts_min,
            color="gray",
            linestyle=":",
            label="Fin du défaut"
        )

        ax.set_title(f"Défaut : {type_defaut}")
        ax.set_xlabel("Temps (minutes)")
        ax.set_ylabel(f"{sortie} ({unite})")
        ax.grid(alpha=0.3)
        ax.legend()

    fig.suptitle(
        f"Supervision du Soft Sensor - {sortie}",
        fontsize=14
    )

    fig.tight_layout()
    plt.savefig(chemin, dpi=150)
    plt.close()