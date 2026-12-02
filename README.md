# Projet Soft Sensor H₂S / SO₂ — Procédé SRU

## 1. Présentation du projet

Ce projet consiste à développer un Soft Sensor pour estimer en continu les concentrations de H₂S et de SO₂ dans un procédé de récupération du soufre (SRU).

Le Soft Sensor utilise les variables du procédé pour estimer les concentrations des gaz à partir de modèles de régression et d'un réseau de neurones MLP.

Le projet comprend également un système de supervision permettant de détecter certaines anomalies et de gérer le basculement entre les mesures de l'analyseur et les estimations du Soft Sensor.

## 2. Objectifs

- Simuler les données d'un procédé SRU.
- Prétraiter les données et détecter les valeurs invalides.
- Construire des variables explicatives avec des retards temporels.
- Comparer un modèle linéaire et un réseau de neurones MLP.
- Évaluer les performances des modèles.
- Détecter les anomalies à l'aide d'une supervision CUSUM.
- Réaliser séparément les estimations de H₂S et de SO₂.

## 3. Structure du projet

```text
SoftSensor_H2S_SO2/
│
├── config.py
├── simulateurs.py
├── pretraitement.py
├── regresseurs.py
├── modeles.py
├── validation.py
├── supervision.py
├── figures.py
├── verifier.py
├── main.py
├── requirements.txt
├── README.md
│
└── resultats/
    ├── H2S/
    │   ├── modele_lineaire.joblib
    │   ├── modele_mlp.joblib
    │   ├── performances.joblib
    │   ├── calibration_cusum.joblib
    │   └── figures/
    │
    └── SO2/
        ├── modele_lineaire.joblib
        ├── modele_mlp.joblib
        ├── performances.joblib
        ├── calibration_cusum.joblib
        └── figures/
```

## 4. Technologies utilisées

- Python
- NumPy
- Pandas
- SciPy
- Scikit-learn
- Matplotlib
- Joblib

## 5. Installation

Créer et activer un environnement virtuel :

```bash
python -m venv .venv
```

Sous Windows PowerShell :

```powershell
.\.venv\Scripts\Activate.ps1
```

Installer les dépendances :

```bash
pip install -r requirements.txt
```

## 6. Exécution

Lancer le programme principal :

```bash
python main.py
```

Le programme exécute successivement les estimations pour H₂S et SO₂.

Les modèles entraînés, les performances, les paramètres de calibration et les figures sont enregistrés dans le dossier `resultats/`.

## 7. Vérification

Pour exécuter les points de contrôle des sept étapes :

```bash
python verifier.py 7
```

## 8. Résultats

Les résultats comprennent :

- Les performances du modèle linéaire.
- Les performances du modèle MLP.
- La comparaison entre les modèles.
- Le rappel des pics.
- L'autocorrélation des résidus.
- Le verdict des critères de performance.
- La calibration CUSUM.
- Les résultats des scénarios de défaut.
- Les figures de corrélation, d'apprentissage, de suivi des prédictions et de diagnostic des résidus.

## 9. Remarque

Les données utilisées dans ce projet sont générées par un simulateur de procédé SRU. Les résultats obtenus doivent donc être interprétés dans le cadre de cette simulation et ne constituent pas une validation industrielle sur des données réelles.