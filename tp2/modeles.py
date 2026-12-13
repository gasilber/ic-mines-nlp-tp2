"""Vos modèles de langue par comptage. Le bigramme est écrit en exemple.

Un modèle lit les n - 1 caractères qui précèdent et donne la probabilité du caractère suivant, où n est
la longueur de ses n-grammes. Il apprend ses comptes avec apprend(mots). Ensuite, proba(contexte,
suivant) rend P(suivant | contexte), où contexte est une chaîne de n - 1 caractères et suivant l'un
des 41 caractères de CARACTERES. Le début de chaque mot est bordé de n - 1 points et sa fin d'un seul.

    python3 -m tp2.score             mesure vos modèles sur le jeu de validation
"""

from collections import Counter

from tp2.donnees import BORD, CARACTERES

# Les réglages que vous choisissez sur le jeu de validation. Le jeu de test mesure ces réglages,
# une seule fois, à la fin (python3 -m tp2.score --test). Remplacez chaque None par votre choix.
CHOIX = {
    "bigramme": {"k": None},
    "trigramme": {"k": None},
    "ngramme": {"n": None, "k": None},     # niveau 2
    "repli": {"n": None, "beta": None},    # niveau 2
}


class Bigramme:
    """Le bigramme du cours 3 : la table des comptes de (caractère, suivant), lissée par ajout de k.

    Le mot « juge » donne les exemples (., j), (j, u), (u, g), (g, e) et (e, .).
    """

    n = 2

    def __init__(self, k=0.01):
        self.k = k
        self.comptes = Counter()   # (contexte, suivant) -> nombre d'exemples
        self.totaux = Counter()    # contexte -> nombre d'exemples

    def apprend(self, mots):
        for mot in mots:
            cs = BORD + mot + BORD
            for a, b in zip(cs, cs[1:]):
                self.comptes[a, b] += 1
                self.totaux[a] += 1
        return self

    def proba(self, contexte, suivant):
        """(N[contexte, suivant] + k) / (N[contexte] + k V). Un Counter rend 0 pour une clé absente."""
        return (self.comptes[contexte, suivant] + self.k) / (self.totaux[contexte] + self.k * len(CARACTERES))


class Trigramme:
    """Niveau 1 : le trigramme, qui lit deux caractères de contexte, lissé par ajout de k.

    Le mot « juge » donne les exemples (.., j), (.j, u), (ju, g), (ug, e) et (ge, .).
    """

    n = 3

    def __init__(self, k=0.01):
        self.k = k
        # À écrire : les comptes du modèle

    def apprend(self, mots):
        # À écrire : compter les exemples des mots
        raise NotImplementedError

    def proba(self, contexte, suivant):
        # À écrire : P(suivant | contexte), où contexte a deux caractères
        raise NotImplementedError


class NGramme:
    """Niveau 2 : les n-grammes pour tout n ≥ 1, lissés par ajout de k. Pour n = 1, le contexte est vide."""

    def __init__(self, n, k=0.01):
        self.n = n
        self.k = k

    def apprend(self, mots):
        raise NotImplementedError

    def proba(self, contexte, suivant):
        raise NotImplementedError


class Repli:
    """Niveau 2 : la table de n-grammes qui se replie sur le contexte plus court (voir l'énoncé)."""

    def __init__(self, n, beta=1.0):
        self.n = n
        self.beta = beta

    def apprend(self, mots):
        raise NotImplementedError

    def proba(self, contexte, suivant):
        raise NotImplementedError
