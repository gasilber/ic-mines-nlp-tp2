"""Le chargement des mots du Code civil et de leurs trois jeux.

    python3 -m tp2.donnees               la taille des jeux et les 41 caractères
    python3 -m tp2.donnees validation    les mots d'un jeu

Les 7 223 mots sont partagés comme au cours 3. Les 722 mots tenus à part du cours forment le jeu de
test. Les 6 501 autres sont partagés à leur tour : 650 forment le jeu de validation et les 5 851
restants le jeu d'apprentissage. Dans chaque jeu, les mots gardent l'ordre du fichier.
"""

import argparse
import json
from pathlib import Path

DONNEES = Path(__file__).resolve().parents[1] / "donnees"
JEUX = ("apprentissage", "validation", "test")
BORD = "."   # le caractère qui borde chaque mot, au début et à la fin


def tous_les_mots():
    """Les 7 223 mots de donnees/civil_mots.txt, dans l'ordre du fichier."""
    return (DONNEES / "civil_mots.txt").read_text(encoding="utf-8").split()


def mots(jeu="apprentissage"):
    """Les mots d'un jeu : « apprentissage », « validation » ou « test »."""
    if jeu not in JEUX:
        raise ValueError(f"jeu inconnu : {jeu!r}, il faut l'un de {JEUX}")
    return json.loads((DONNEES / "jeux.json").read_text(encoding="utf-8"))[jeu]


# Les 41 caractères : le point, qui a le numéro 0, puis les 40 caractères des mots dans l'ordre de Python.
CARACTERES = [BORD] + sorted(set("".join(tous_les_mots())))
V = len(CARACTERES)


def main():
    ap = argparse.ArgumentParser(description="Affiche les jeux du TP 2 ou les mots de l'un d'eux.")
    ap.add_argument("jeu", nargs="?", choices=JEUX, help="le jeu dont il faut afficher les mots")
    a = ap.parse_args()
    if a.jeu:
        print("\n".join(mots(a.jeu)))
        return
    for jeu in JEUX:
        m = mots(jeu)
        n_mots = f"{len(m):>5,}".replace(",", " ")
        n_car = f"{sum(len(x) + 1 for x in m):>6,}".replace(",", " ")
        print(f"{jeu:<14} {n_mots} mots, {n_car} caractères à prédire (les lettres et le point final de chaque mot)")
    print(f"\nV = {V} caractères : {''.join(CARACTERES)}")


if __name__ == "__main__":
    main()
