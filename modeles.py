"""
Étapes 4 et 5 : modèle linéaire de référence, puis MLP avec arrêt anticipé.
"""

import copy
import warnings

import numpy as np

from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


# ============================================================
# ETAPE 4 : MODELE LINEAIRE DE REFERENCE
# ============================================================

class Lineaire:
    """Moindres carrés avec constante : y = b0 + b1 x1 + ... + bp xp."""

    def fit(self, X, y):

        # Ajouter une colonne de 1 pour calculer la constante b0
        A = np.c_[np.ones(len(X)), np.asarray(X, float)]

        # Calculer les coefficients par la méthode des moindres carrés
        self.coef, *_ = np.linalg.lstsq(
            A,
            np.asarray(y, float),
            rcond=None
        )

        return self

    def predict(self, X):

        # Calculer les prédictions du modèle
        return np.c_[np.ones(len(X)), np.asarray(X, float)] @ self.coef

    @property
    def n_parametres(self):

        # Retourner le nombre total de coefficients
        return self.coef.size


# ============================================================
# ETAPE 5 : RESEAU DE NEURONES MLP
# ============================================================

class MLP:
    """
    MLP à une couche cachée.
    L'arrêt anticipé utilise le bloc de VALIDATION chronologique.
    """

    def __init__(self, cachees=10, graine=0, epoques_max=400, patience=40):

        # Définir le nombre de neurones, la graine et les paramètres d'arrêt
        self.cachees = cachees
        self.graine = graine
        self.epoques_max = epoques_max
        self.patience = patience

    def fit(self, X_a, y_a, X_v, y_v):

        # 1) Normalisation calculée sur l'apprentissage seulement
        self.sx = StandardScaler().fit(np.asarray(X_a, float))

        self.sy = StandardScaler().fit(
            np.asarray(y_a, float).reshape(-1, 1)
        )

        # Transformer les entrées d'apprentissage et de validation
        A = self.sx.transform(np.asarray(X_a, float))
        V = self.sx.transform(np.asarray(X_v, float))

        # Transformer les sorties d'apprentissage et de validation
        ya = self.sy.transform(
            np.asarray(y_a, float).reshape(-1, 1)
        ).ravel()

        yv = self.sy.transform(
            np.asarray(y_v, float).reshape(-1, 1)
        ).ravel()

        # Créer le réseau de neurones
        reseau = MLPRegressor(
            hidden_layer_sizes=(self.cachees,),
            activation="tanh",
            learning_rate_init=0.004,
            batch_size=64,
            alpha=1e-4,
            random_state=self.graine
        )

        # 2) Entraîner une époque à la fois
        # Conserver les poids de la meilleure époque
        self.courbe = []
        meilleur = np.inf
        attente = 0

        with warnings.catch_warnings():

            warnings.simplefilter("ignore", ConvergenceWarning)

            for _ in range(self.epoques_max):

                # Entraîner le réseau pendant une époque
                reseau.partial_fit(A, ya)

                # Calculer l'erreur quadratique sur la validation
                err = float(
                    np.mean((reseau.predict(V) - yv) ** 2)
                )

                self.courbe.append(err)

                # Vérifier si l'erreur s'est améliorée
                if err < meilleur - 1e-5:

                    meilleur = err
                    attente = 0

                    # Sauvegarder les meilleurs poids
                    poids = (
                        copy.deepcopy(reseau.coefs_),
                        copy.deepcopy(reseau.intercepts_)
                    )

                else:

                    # Compter les époques sans amélioration
                    attente += 1

                    # Arrêter si la patience est atteinte
                    if attente >= self.patience:
                        break

        # 3) Restaurer les poids de la meilleure époque
        reseau.coefs_, reseau.intercepts_ = poids

        self.reseau = reseau

        # Enregistrer la meilleure époque
        self.meilleure_epoque = int(np.argmin(self.courbe)) + 1

        return self

    def predict(self, X):

        # Calculer les prédictions après normalisation des entrées
        brut = self.reseau.predict(
            self.sx.transform(np.asarray(X, float))
        )

        # Revenir à l'échelle originale de la sortie
        return self.sy.inverse_transform(
            brut.reshape(-1, 1)
        ).ravel()

    @property
    def n_parametres(self):

        # Compter les poids et les biais du réseau
        return int(
            sum(c.size for c in self.reseau.coefs_)
            + sum(b.size for b in self.reseau.intercepts_)
        )
