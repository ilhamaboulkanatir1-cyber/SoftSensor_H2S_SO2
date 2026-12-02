"""
Configuration du projet Soft Sensor H2S / SO2.

Procédé : Récupération du soufre (SRU).
"""

# Remplacer par votre numéro d'étudiant 'ILHAM ABOULKANATIR'
GRAINE = 20502725

# Procédé attribué au groupe
PROCEDE = "sru"

# Configuration du procédé
REGLAGES = {

    "sru": {

        "sortie": "H2S",

        "retards": None,

        "retards_communs": [0, 5, 7, 9],

        "fractions": (0.40, 0.13),

        "cachees": 8,

        # Architectures à comparer selon le tutoriel
        "neurones_a_tester": [2, 4, 8, 11, 16, 24],

        "decalage_cible": 0,

        "retards_y": [],

        "fusion_pied": False,

        "selection_corr": None,

        "reference": "lineaire",

        "criteres": {
            "R_min": 0.90,
            "RMSE_max": 0.08,
            "gain_min": 1.05,
            "biais_max": 0.20
        },
    },
}