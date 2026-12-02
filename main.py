"""
Projet Soft Sensor H2S / SO2
Procédé : Récupération du soufre (SRU).

Programme principal :
Exécution de la chaîne complète du capteur logiciel.
"""

# ============================================================
# 1. IMPORTATION DES BIBLIOTHEQUES
# ============================================================

import numpy as np
import pandas as pd
from pathlib import Path
import joblib
import argparse

# ============================================================
# 2. IMPORTATION DES MODULES DU PROJET
# ============================================================

import config
import simulateurs
import pretraitement
import regresseurs
import modeles
import validation
import supervision
import figures


# ============================================================
# 3. CONFIGURATION GENERALE
# ============================================================

# Fixer la graine pour rendre les résultats reproductibles
#GRAINE = config.GRAINE
# Récupérer la graine depuis la ligne de commande
# Si aucune graine n'est fournie, utiliser celle de config.py
parser = argparse.ArgumentParser(
    description="Projet Soft Sensor H2S / SO2 - Procédé SRU"
)

parser.add_argument(
    "--graine",
    type=int,
    default=config.GRAINE,
    help="Numéro de graine pour reproduire les expériences"
)

# Choisir le dossier où enregistrer les résultats
parser.add_argument(
    "--dossier-resultats",
    type=str,
    default="resultats",
    help="Dossier de sauvegarde des résultats"
)

args = parser.parse_args()
GRAINE = args.graine

print(f"Graine utilisée : {GRAINE}")

# Récupérer le procédé choisi
PROCEDE = config.PROCEDE

# Récupérer les paramètres du procédé SRU
PARAMETRES = config.REGLAGES[PROCEDE]

# Définir le dossier des résultats
DOSSIER_RESULTATS = Path(args.dossier_resultats)

# Créer le dossier s'il n'existe pas
DOSSIER_RESULTATS.mkdir(parents=True, exist_ok=True)

# ============================================================
# 4. FONCTION POUR AFFICHER LES ETAPES
# ============================================================

def titre(texte):
    """Afficher clairement le titre de chaque étape."""

    print("\n" + "=" * 65)
    print(f"=== {texte} ===")
    print("=" * 65)


# ============================================================
# 5. GENERATION DES DONNEES DU PROCEDE
# ============================================================

def executer_sortie(SORTIE):
    
    # Initialiser le générateur du procédé SRU
    procede = simulateurs.PROCEDES[PROCEDE]

    # Générer les données avec la graine définie dans config.py
    d = procede.generer(graine=GRAINE)

    # Récupérer les entrées et les sorties mesurées
    X_brut = d.X.copy()
    Y_brut = d.y_mesure.copy()

    # Récupérer la sortie étudiée
    #SORTIE = PARAMETRES["sortie"]

    # Créer le dossier des figures
    # Créer un dossier indépendant pour chaque sortie
    DOSSIER_SORTIE = DOSSIER_RESULTATS / SORTIE
    DOSSIER_SORTIE.mkdir(exist_ok=True)

    # Créer le dossier des figures de cette sortie
    DOSSIER_FIGURES = DOSSIER_SORTIE / "figures"
    DOSSIER_FIGURES.mkdir(exist_ok=True)

    # Afficher les informations du procédé
    titre("ÉTAPE 1 - Génération des données")

    print(f"Procédé : {PROCEDE}")
    print(f"Sortie étudiée : {SORTIE}")
    print(f"Nombre d'échantillons : {len(X_brut)}")
    print(f"Nombre d'entrées : {X_brut.shape[1]}")
    print(f"Pas d'échantillonnage : {d.Ts_min} minute(s)")

    print("\nDimensions des données :")
    print("X :", X_brut.shape)
    print("Y :", Y_brut.shape)

    # ========================================================
    # 6. NETTOYAGE DES DONNEES
    # ========================================================

    titre("ÉTAPE 2 - Nettoyage")

    # Choisir la première entrée pour comparer les détecteurs
    col = d.X.columns[0]

    # Remplacer les valeurs invalides (-9999) par NaN
    x = pretraitement.marquer_invalides(
        d.X[[col]]
    )[col].to_numpy()

    # Récupérer le masque des anomalies injectées par le simulateur
    # Utilisé uniquement pour évaluer les détecteurs
    vrai = (
        d.masques[col].to_numpy()
        & ~np.isnan(x)
    )

    # Appliquer les trois méthodes de détection
    m3 = pretraitement.regle_3sigma(x)
    mh = pretraitement.hampel(x)
    mhg = pretraitement.hampel_glissant(x)

        # Comparer les performances des détecteurs
    resultats_detecteurs = []

    for nom, masque in (
        ("Règle 3 sigma", m3),
        ("Hampel global", mh),
        ("Hampel glissant", mhg)
    ):

        score = pretraitement.score_detection(
            masque,
            vrai
        )

        # Ajouter les résultats dans le tableau
        resultats_detecteurs.append({
            "Detecteur": nom,
            "Precision": score["precision"],
            "Rappel": score["rappel"],
            "Signales": score["signales"]
        })

        print(
            f"{nom:16s} "
            f"précision {score['precision']:.2f} "
            f"rappel {score['rappel']:.2f} "
            f"signalés {score['signales']}"
        )

    # Créer un DataFrame avec les résultats
    tableau_detecteurs = pd.DataFrame(resultats_detecteurs)

    # Sauvegarder le tableau au format CSV
    tableau_detecteurs.to_csv(
        DOSSIER_SORTIE / "comparaison_detecteurs.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # Générer la figure comparative
    figures.comparaison_detecteurs(
        tableau_detecteurs,
        DOSSIER_FIGURES / "02_comparaison_detecteurs.png"
    )

        # Tracer l'historique brut annoté de la sortie étudiée
    signal_brut = pretraitement.marquer_invalides(
        d.y_mesure[[SORTIE]]
    )[SORTIE].to_numpy()

    masque_anomalies = (
        d.masques[SORTIE].to_numpy()
        & np.isfinite(signal_brut)
    )

    figures.historique_brut_annote(
        signal=signal_brut,
        masque_anomalies=masque_anomalies,
        evenements_reels=d.evenements_reels,
        Ts_min=d.Ts_min,
        unite=d.meta["unite"],
        nom_variable=SORTIE,
        chemin=DOSSIER_FIGURES / "01_historique_brut_annote.png"
    )

    # Préparer les données brutes sans les modifier
    X_brut = pretraitement.marquer_invalides(d.X)

    # Nettoyer les entrées et la sortie mesurée
    X_net = pretraitement.nettoyer(X_brut)
    Y_net = pretraitement.nettoyer(d.y_mesure)

    # Afficher le nombre de valeurs manquantes restantes
    print(
        "NaN restants après nettoyage : "
        f"X = {int(X_net.isna().sum().sum())}, "
        f"y = {int(Y_net.isna().sum().sum())}"
    )

    # ========================================================
    # 7. CONSTRUCTION DES REGRESSEURS ET DECOUPAGE
    # ========================================================

    titre("ÉTAPE 3 - Régresseurs et découpage")

    # Définir les retards pour chaque variable d'entrée
    retards = PARAMETRES["retards"] or {
        c: PARAMETRES["retards_communs"]
        for c in X_net.columns
    }

    # Conserver la sortie publiée par l'analyseur
    y_pub = Y_net[SORTIE].rename(f"{SORTIE}_pub")

    # Décaler la cible selon le retard de l'analyseur
    cible = Y_net[SORTIE].shift(
        -PARAMETRES["decalage_cible"]
    )

    # Construire les régresseurs et aligner les données
    R_entrees, y = regresseurs.aligner(
        regresseurs.construire_regresseurs(X_net, retards),
        cible
    )

    # Découper les données dans l'ordre chronologique
    idx_a, idx_v, idx_c = regresseurs.decouper_chrono(
        R_entrees.index,
        *PARAMETRES["fractions"]
    )

    # Calculer les corrélations uniquement sur l'apprentissage
    corr = regresseurs.correlations(
        R_entrees.loc[idx_a],
        y.loc[idx_a]
    )

    print(
        "Régresseurs les plus corrélés :",
        ", ".join(
            f"{nom} ({valeur:.2f})"
            for nom, valeur in corr.head(5).items()
        )
    )

    # Afficher les régresseurs les plus corrélés
    figures.barres_correlation(
        corr.head(20),
        DOSSIER_FIGURES / "03_correlations.png",
        "Corrélation régresseur / sortie (apprentissage)"
    )

    # Sélectionner les régresseurs selon le seuil configuré
    if PARAMETRES["selection_corr"]:
        garde = list(
            corr[corr > PARAMETRES["selection_corr"]].index
        )
    else:
        garde = list(R_entrees.columns)

    # Reconstruire les régresseurs avec les éventuels retards de sortie
    R_tout = regresseurs.construire_regresseurs(
        X_net,
        retards,
        y_pub,
        PARAMETRES["retards_y"]
    )

    # Ajouter les sorties publiées si le procédé utilise une structure NARX
    garde += [
        c for c in R_tout.columns
        if c.startswith(f"{SORTIE}_pub")
    ]

    # Aligner les régresseurs finaux avec la cible
    R, y = regresseurs.aligner(
        R_tout[garde],
        cible
    )

    # Conserver uniquement les indices communs aux trois blocs
    idx_a, idx_v, idx_c = (
        np.intersect1d(R.index, i)
        for i in (idx_a, idx_v, idx_c)
    )

    print(f"{R.shape[1]} régresseurs retenus, {len(R)} lignes valides")
    print(
        f"Blocs : apprentissage {len(idx_a)}, "
        f"validation {len(idx_v)}, contrôle {len(idx_c)}"
    )

    # Préparer les trois blocs chronologiques
    R_a = R.loc[idx_a]
    R_v = R.loc[idx_v]
    R_c = R.loc[idx_c]

    y_a = y.loc[idx_a]
    y_v = y.loc[idx_v]

    # ========================================================
    # 8. MODELE LINEAIRE DE REFERENCE
    # ========================================================

    titre("ÉTAPE 4 - Modèle linéaire de référence")

    # Récupérer la vraie sortie uniquement pour l'évaluation finale
    # Ces valeurs ne sont jamais utilisées pendant l'apprentissage
    verite = d.y_vrai[SORTIE].loc[idx_c].to_numpy()

    # Entraîner le modèle linéaire sur le bloc d'apprentissage
    lin = modeles.Lineaire().fit(R_a, y_a)

    # Sauvegarder le modèle linéaire entraîné
    joblib.dump(
        lin,
    DOSSIER_SORTIE / "modele_lineaire.joblib"
    )

    # Prédire la sortie sur le bloc de contrôle
    p_lin = lin.predict(R_c)

    # Calculer les performances du modèle linéaire
    m_lin = validation.metriques(verite, p_lin)

    # Afficher les résultats
    print(
        f"Linéaire ({lin.n_parametres} paramètres) : "
        + " ".join(
            f"{k} {v:.4g}"
            for k, v in m_lin.items()
        )
    )

    # ========================================================
    # 9. RESEAU DE NEURONES MLP
    # ========================================================

    titre("ÉTAPE 5 - Réseau MLP et sélection de l'architecture")

    # --------------------------------------------------------
    # 9.1 Comparaison des architectures sur la validation
    # --------------------------------------------------------

    resultats_architectures = []
    modeles_candidats = []

    # Tester les différentes tailles de la couche cachée
    for n in PARAMETRES["neurones_a_tester"]:

        print(
            f"\nTest de l'architecture avec "
            f"{n} neurones cachés..."
        )

        # Créer et entraîner le modèle MLP
        # L'apprentissage utilise uniquement le bloc d'apprentissage
        # La validation sert à l'arrêt anticipé
        modele_candidat = modeles.MLP(
            n,
            graine=GRAINE
        ).fit(
            R_a,
            y_a,
            R_v,
            y_v
        )

        # Prédire sur le bloc de validation
        predictions_validation = modele_candidat.predict(R_v)

        # Calculer les métriques de validation
        metriques_validation = validation.metriques(
            y_v,
            predictions_validation
        )

        # Enregistrer les résultats de l'architecture
        resultats_architectures.append({
            "Neurones caches": n,
            "RMSE validation": metriques_validation["RMSE"],
            "MAE validation": metriques_validation["MAE"],
            "R validation": metriques_validation["R"],
            "Nombre parametres": modele_candidat.n_parametres,
            "Meilleure epoque": modele_candidat.meilleure_epoque
        })

        # Conserver le modèle entraîné
        modeles_candidats.append(modele_candidat)

    # --------------------------------------------------------
    # 9.2 Choix de la meilleure architecture
    # --------------------------------------------------------

    # Construire le tableau comparatif
    tableau_architectures = pd.DataFrame(
        resultats_architectures
    )

    print("\nComparaison des architectures :")
    print(tableau_architectures.to_string(index=False))

    # Sélectionner l'architecture avec le RMSE validation minimal
    meilleur_indice = tableau_architectures[
        "RMSE validation"
    ].idxmin()

    # Récupérer le meilleur modèle
    mlp = modeles_candidats[meilleur_indice]

    # Récupérer le nombre de neurones de la meilleure architecture
    meilleur_nombre_neurones = PARAMETRES[
        "neurones_a_tester"
    ][meilleur_indice]

    print(
        f"\nMeilleure architecture sélectionnée : "
        f"{meilleur_nombre_neurones} neurones cachés"
    )

    # Sauvegarder le tableau de comparaison
    tableau_architectures.to_csv(
        DOSSIER_SORTIE / "selection_neurones.csv",
        index=False
    )

    # Tracer la comparaison des architectures MLP
    figures.comparaison_architectures(
        tableau_architectures,
        DOSSIER_FIGURES / "05_comparaison_architectures.png"
    )

    # --------------------------------------------------------
    # 9.3 Évaluation finale sur le bloc de contrôle
    # --------------------------------------------------------

    # Prédire la sortie sur le bloc de contrôle
    p_mlp = mlp.predict(R_c)

    # Calculer les performances finales du MLP
    m_mlp = validation.metriques(
        verite,
        p_mlp
    )

    # Sauvegarder le modèle MLP sélectionné
    joblib.dump(
        mlp,
        DOSSIER_SORTIE / "modele_mlp.joblib"
    )

    # Afficher l'architecture et les performances finales
    print(
        f"\nMLP {R.shape[1]}-{meilleur_nombre_neurones}-1 "
        f"({mlp.n_parametres} paramètres)"
    )

    print(
        f"Meilleure époque : "
        f"{mlp.meilleure_epoque}/{len(mlp.courbe)}"
    )

    print(
        "Performances sur le bloc de contrôle : "
        + " | ".join(
            f"{k} = {v:.4f}"
            for k, v in m_mlp.items()
        )
    )

    # Tracer la courbe d'apprentissage du meilleur modèle
    figures.courbe_apprentissage(
        mlp.courbe,
        mlp.meilleure_epoque,
        DOSSIER_FIGURES / "05_apprentissage.png"
    )
    # ========================================================
    # 10. VALIDATION DES PERFORMANCES
    # ========================================================

    titre("ÉTAPE 6 - Validation des performances")

    # Calculer le rappel des pics sur le bloc de contrôle
    rappel = validation.rappel_pics(
        verite,
        p_mlp,
        quantile=0.95,
        tolerance=3
    )

    print(f"Rappel des pics du MLP : {rappel:.4f}")

    # Calculer l'autocorrélation des résidus du MLP
    residus = verite - p_mlp

    print("Autocorrélation des résidus :")
    for retard in (1, 5, 10, 20):
        ac = validation.autocorrelation(residus, retard)
        print(f"Retard {retard:2d} : {ac:.4f}")

    # Comparer le MLP au modèle linéaire
    print("\nComparaison avec le modèle linéaire :")

    for nom, metriques in (
        ("Linéaire", m_lin),
        ("MLP", m_mlp)
    ):
        print(
            f"{nom:10s} : "
            + " | ".join(
                f"{k} = {v:.4f}"
                for k, v in metriques.items()
            )
        )

    # Vérifier les critères de performance définis dans config.py
    sigma_y = float(np.std(verite))

    tableau_verdict = validation.verdict(
        m_mlp,
        m_lin,
        sigma_y,
        PARAMETRES["criteres"],
        nom_ref="linéaire"
    )

    print("\nVerdict des critères :")
    print(tableau_verdict)

    # Sauvegarder le tableau des critères au format CSV
    tableau_verdict.to_csv(
        DOSSIER_SORTIE / "tableau_criteres_acceptation.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # Sauvegarder les métriques et le verdict des modèles
    resultats_performance = {
        "sortie": SORTIE,
        "architecture_mlp": {
            "neurones_caches": meilleur_nombre_neurones,
            "nombre_parametres": mlp.n_parametres,
            "meilleure_epoque": mlp.meilleure_epoque
        },
        "selection_architectures": tableau_architectures.to_dict(
            orient="records"
        ),
        "lineaire": m_lin,
        "mlp": m_mlp,
        "rappel_pics": rappel,
        "autocorrelation_residus": {
            str(retard): validation.autocorrelation(residus, retard)
            for retard in (1, 5, 10, 20)
        },
        "verdict": tableau_verdict.to_dict(orient="records")
    }

    joblib.dump(
        resultats_performance,
        DOSSIER_SORTIE / "performances.joblib"
    )

    # Tracer la comparaison entre les valeurs vraies et les prédictions
    figures.suivi(
    verite,
    {
        "Modèle linéaire": p_lin,
        "Modèle MLP": p_mlp
    },
    d.Ts_min,
    d.meta["unite"],
    SORTIE,
    DOSSIER_FIGURES / "06_suivi_predictions.png"
)

    # Tracer les quatre graphiques de diagnostic des résidus
    figures.quatre_plot(
    residus,
    d.Ts_min,
    d.meta["unite"],
    DOSSIER_FIGURES / "07_diagnostic_residus.png"
)

        # ========================================================
    # 11. SUPERVISION DU CAPTEUR LOGICIEL
    # ========================================================

    titre("ÉTAPE 7 - Supervision en service")

    # Construire les régresseurs utilisés par le modèle logiciel
    R_s = R_tout[garde]

    # Créer une série de prédictions en conservant les indices originaux
    soft = pd.Series(np.nan, index=R_s.index, dtype=float)

    # Identifier les lignes qui ne contiennent aucune valeur manquante
    ok = R_s.notna().all(axis=1)

    # Calculer les estimations uniquement sur les lignes valides
    soft.loc[ok] = mlp.predict(R_s.loc[ok])

    # Récupérer les mesures de l'analyseur avec leurs indices
    y_ana = pretraitement.marquer_invalides(
        d.y_mesure
    )[SORTIE]

    # Récupérer la vraie sortie avec ses indices
    y_ref = d.y_vrai[SORTIE]

    # Calibrer uniquement sur les indices de validation
    residus_supervision = (
        y_ana.loc[idx_v] - soft.loc[idx_v]
    ).to_numpy()

    p = supervision.calibrer(
        residus_supervision,
        k=1.0,
        marge=2.5,
        z_max=3.0
    )

    print(
        f"Calibration : mu = {p['mu']:.3g}, "
        f"sigma = {p['sigma']:.3g}, "
        f"h = {p['h']:.1f}"
    )

    # Sauvegarder les paramètres de calibration CUSUM
    joblib.dump(
        p,
        DOSSIER_SORTIE / "calibration_cusum.joblib"
    )

    # Sélectionner les 1000 premiers échantillons du bloc de contrôle
    idx_test = idx_c[:1000]

    # Extraire les données en conservant le même alignement
    y_ana_test = y_ana.loc[idx_test].to_numpy()
    soft_test = soft.loc[idx_test].to_numpy()
    y_ref_test = y_ref.loc[idx_test].to_numpy()

    L = len(idx_test)

    # Tester le fonctionnement normal sans panne
    nominal = supervision.superviser(
        y_ana_test,
        soft_test,
        p
    )

    print(
        f"Rejeu sans panne : alarme = {nominal['alarme']}"
    )

    # Définir le début et la durée des défauts
    t0 = int(0.4 * L)
    duree = int(0.4 * L)

    # Stocker les résultats des essais de supervision
    resultats_supervision = []

    # Stocker les signaux utilisés pour tracer la figure
    resultats_defauts = {}

    # Tester les quatre types de défauts
    for type_defaut, amplitude in (
        ("maintenance", 0),
        ("biais", 5 * p["sigma"]),
        ("derive", 12 * p["sigma"]),
        ("gel", 0)
    ):

        # Injecter le défaut dans le signal de l'analyseur
        y_deg = supervision.injecter_defaut(
            y_ana_test,
            type_defaut,
            t0,
            duree,
            amplitude
        )

        # Appliquer la supervision au signal dégradé
        resultat = supervision.superviser(
            y_deg,
            soft_test,
            p
        )

        # Conserver les signaux pour tracer la supervision
        resultats_defauts[type_defaut] = {
            "analyseur": y_deg,
            "valeur": resultat["valeur"]
        }

        # Déterminer la fenêtre du défaut
        fenetre = slice(t0, t0 + duree)

        # Vérifier si le défaut a été détecté
        if type_defaut == "maintenance":
            detectee = bool(
                np.all(
                    resultat["source"][fenetre] == "logiciel"
                )
            )
            delai = 0

        else:
            detectee = (
                resultat["alarme"] is not None
                and resultat["alarme"] >= t0
            )

            delai = (
                resultat["alarme"] - t0
                if detectee else None
            )

        # Calculer l'erreur de la valeur publiée
        rmse_publie = float(
            np.sqrt(
                np.nanmean(
                    (
                        resultat["valeur"][fenetre]
                        - y_ref_test[fenetre]
                    ) ** 2
                )
            )
        )

        # Calculer le RMSE de l'analyseur seul sur la même fenêtre
        rmse_analyseur = float(
            np.sqrt(
                np.nanmean(
                    (
                        y_ana_test[fenetre]
                        - y_ref_test[fenetre]
                    ) ** 2
                )
            )
        )

        # Ajouter les résultats de ce défaut au tableau
        resultats_supervision.append({
            "Defaut": type_defaut,
            "Detecte": detectee,
            "Delai_detection": delai,
            "RMSE_analyseur": rmse_analyseur,
            "RMSE_publie": rmse_publie
        })

        print(
            f"{type_defaut:12s} : "
            f"détectée = {'oui' if detectee else 'NON'}, "
            f"délai = {delai}, "
            f"RMSE publié = {rmse_publie:.4f}"
        )

    # --------------------------------------------------------
    # 11.1 Sauvegarde des résultats des quatre défauts
    # --------------------------------------------------------

    # Créer et sauvegarder le tableau des quatre défauts
    tableau_supervision = pd.DataFrame(resultats_supervision)

    tableau_supervision.to_csv(
        DOSSIER_SORTIE / "tableau_supervision.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # Tracer et sauvegarder la figure de supervision
    figures.supervision_defauts(
        y_analyseur=y_ana_test,
        y_soft=soft_test,
        resultats_defauts=resultats_defauts,
        debut=t0,
        duree=duree,
        Ts_min=d.Ts_min,
        unite=d.meta["unite"],
        sortie=SORTIE,
        chemin=DOSSIER_FIGURES / "08_supervision.png"
    )

    # --------------------------------------------------------
    # 11.2 Comparaison des seuils CUSUM
    # --------------------------------------------------------

    # Stocker les résultats de comparaison des seuils CUSUM
    resultats_seuils = []

    # Comparer trois valeurs du seuil CUSUM
    for facteur in (0.5, 1.0, 2.0):

        # Créer une copie des paramètres avec le nouveau seuil
        p_test = p.copy()
        p_test["h"] = facteur * p["h"]

        # Tester le signal normal pour compter les fausses alarmes
        resultat_normal = supervision.superviser(
            y_ana_test,
            soft_test,
            p_test
        )

        fausse_alarme = resultat_normal["alarme"] is not None

        # Injecter un défaut de dérive
        y_derive = supervision.injecter_defaut(
            y_ana_test,
            "derive",
            t0,
            duree,
            12 * p["sigma"]
        )

        # Tester la détection de la dérive
        resultat_derive = supervision.superviser(
            y_derive,
            soft_test,
            p_test
        )

        detectee = (
            resultat_derive["alarme"] is not None
            and resultat_derive["alarme"] >= t0
        )

        delai = (
            resultat_derive["alarme"] - t0
            if detectee else None
        )

        # Enregistrer les résultats
        resultats_seuils.append({
            "Facteur_h": facteur,
            "Seuil_h": p_test["h"],
            "Fausse_alarme": fausse_alarme,
            "Derive_detectee": detectee,
            "Delai_detection": delai
        })

    # Créer et sauvegarder le tableau de comparaison des seuils
    tableau_seuils = pd.DataFrame(resultats_seuils)

    tableau_seuils.to_csv(
        DOSSIER_SORTIE / "comparaison_seuils_cusum.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\nComparaison des seuils CUSUM :")
    print(tableau_seuils.to_string(index=False))

# ============================================================
# 12. EXECUTION DES DEUX SORTIES DU PROCEDE SRU
# ============================================================

if __name__ == "__main__":

    # Exécuter le projet pour H2S puis pour SO2
    for sortie in ("H2S", "SO2"):

        titre(f"PROJET SOFT SENSOR - {sortie}")

        executer_sortie(sortie)