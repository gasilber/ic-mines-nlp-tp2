"""Construit les jeux du TP 2 et, si la correction est là, les pertes de référence.

    python3 outils/prepare.py

donnees/jeux.json reprend le partage du cours 3 (chiffres.py du dépôt ic-mines-nlp) : les mots sont
mélangés par random.Random(2026) et les 722 premiers du mélange sont les mots tenus à part du cours,
qui forment ici le jeu de test. Les 650 suivants forment le jeu de validation, un dixième des 6 501
mots d'apprentissage du cours. Le reste forme le jeu d'apprentissage. Dans chaque jeu, les mots
gardent l'ordre du fichier. Le jeu d'apprentissage et le jeu de validation réunis sont donc les mots
d'apprentissage du cours.

donnees/references.json donne la perte de chaque modèle de la correction sur le jeu de validation,
appris sur le jeu d'apprentissage, pour chaque réglage du tableau de python3 -m tp2.score. La
commande de score s'en sert pour dire si un modèle est conforme. La correction (correction/) n'est
pas dans git : sans elle, ce fichier n'est pas refait.
"""

import json
import random
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))
from tp2 import donnees  # noqa: E402

GRAINE = 2026


def jeux():
    mots = donnees.tous_les_mots()
    ordre = list(range(len(mots)))
    random.Random(GRAINE).shuffle(ordre)
    n_test = len(mots) // 10
    test = set(ordre[:n_test])
    n_validation = (len(mots) - n_test) // 10
    validation = set(ordre[n_test:n_test + n_validation])
    return {
        "apprentissage": [m for i, m in enumerate(mots) if i not in test and i not in validation],
        "validation": [m for i, m in enumerate(mots) if i in validation],
        "test": [m for i, m in enumerate(mots) if i in test],
    }


def ecrit_json(chemin, valeur):
    texte = json.dumps(valeur, ensure_ascii=False, indent=1) + "\n"
    chemin.write_text(texte, encoding="utf-8")
    print(f"écrit : {chemin.relative_to(RACINE)}")


def main():
    j = jeux()
    ecrit_json(RACINE / "donnees" / "jeux.json", j)
    print(", ".join(f"{nom} : {len(m)} mots" for nom, m in j.items()))
    if not (RACINE / "correction" / "modeles.py").exists():
        print("correction/modeles.py manque : donnees/references.json n'est pas refait.")
        return
    from tp2 import score
    import importlib
    correction = importlib.import_module("correction.modeles")
    ecrit_json(RACINE / "donnees" / "references.json", score.references(correction))


if __name__ == "__main__":
    main()
