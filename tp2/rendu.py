"""Le rendu du TP 2 : un seul fichier à déposer.

    python3 -m tp2.rendu

La commande lit votre adresse électronique en tête de RESULTATS.md et vérifie que ses parties
obligatoires sont remplies. Elle mesure ensuite vos modèles sur le jeu de validation et, avec les
réglages de CHOIX, sur le jeu de test. Elle écrit enfin, à la racine du dépôt, le fichier
tp2-<adresse>.zip. Il contient tp2/modeles.py, tp2/neuronal.py, RESULTATS.md, les pertes (scores.md
et scores.json) et, si vous avez fait le défi, neuronal.json. Relancer la commande remplace le fichier.
"""

import argparse
import ast
import importlib
import json
import math
import platform
import re
import sys
import zipfile
from datetime import datetime
from pathlib import Path

from . import donnees, score

RACINE = Path(__file__).resolve().parents[1]
DEPOT = "https://cloud.minesparis.psl.eu/index.php/s/jHW4F7fL6GdIEBA"   # le dossier de dépôt du cloud de l'école
PARTIES = ["Le trigramme contre le bigramme", "Le lissage", "Des mots tirés", "L'assistant de programmation"]
R_ADRESSE = re.compile(r"(?m)^Adresse électronique\s*:[ \t]*(?P<adresse>[^\n]*?)[ \t]*$")
R_COURRIEL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")


def sans_commentaires(texte):
    return re.sub(r"<!--.*?-->", "", texte, flags=re.S)


def parties(texte):
    """Les parties « ## titre » d'un texte Markdown, avec leur contenu sans les commentaires."""
    morceaux = re.split(r"(?m)^##[ \t]+(.+?)[ \t]*$", sans_commentaires(texte))
    return {titre.strip().replace("’", "'"): corps.strip() for titre, corps in zip(morceaux[1::2], morceaux[2::2])}


def verifie_resultats(chemin):
    """L'adresse donnée par RESULTATS.md et la liste de ce qui manque."""
    if not chemin.exists():
        return None, [f"{chemin.name} manque à la racine du dépôt."]
    return verifie_texte(chemin.read_text(encoding="utf-8"))


def verifie_texte(texte):
    """L'adresse donnée par le texte d'un RESULTATS.md et la liste de ce qui manque."""
    manques = []
    m = R_ADRESSE.search(sans_commentaires(texte))
    adresse = m["adresse"].strip("<> ").lower() if m else ""
    if not R_COURRIEL.fullmatch(adresse):
        manques.append("La ligne « Adresse électronique : » doit donner votre adresse, comme prenom.nom@exemple.fr.")
        adresse = None
    trouvees = parties(texte)
    for titre in PARTIES:
        if titre not in trouvees:
            manques.append(f"La partie « ## {titre} » a disparu. Reprenez-la du modèle de RESULTATS.md.")
        elif not trouvees[titre]:
            manques.append(f"La partie « {titre} » est vide.")
    return adresse, manques


def imports_hors_bibliotheque(chemin):
    """Les modules importés par le fichier qui ne sont ni dans la bibliothèque standard ni tp2.donnees.

    Python 3.9 ne donne pas la liste des modules de la bibliothèque standard : seuls les modules du
    paquet tp2 y sont alors vérifiés.
    """
    standard = getattr(sys, "stdlib_module_names", None)
    suspects = set()
    for noeud in ast.walk(ast.parse(chemin.read_text(encoding="utf-8"))):
        if isinstance(noeud, ast.Import):
            noms = [a.name for a in noeud.names]
        elif isinstance(noeud, ast.ImportFrom):
            base = "tp2" + ("." + noeud.module if noeud.module else "") if noeud.level else noeud.module
            noms = [f"{base}.{a.name}" if base == "tp2" else base for a in noeud.names]
        else:
            continue
        for nom in noms:
            if nom.split(".")[0] == "tp2":
                if nom != "tp2.donnees":
                    suspects.add(nom)
            elif standard is not None and nom.split(".")[0] not in standard:
                suspects.add(nom)
    return sorted(suspects)


def nom_de_fichier(adresse):
    return "tp2-" + re.sub(r"[^a-z0-9._@+-]", "_", adresse) + ".zip"


def enumere(mots):
    return mots[0] if len(mots) == 1 else ", ".join(mots[:-1]) + " et " + mots[-1]


def pour_json(v):
    """Une valeur que json écrit en JSON strict : l'infini devient la chaîne « inf »."""
    if isinstance(v, float) and math.isinf(v):
        return "inf"
    if isinstance(v, dict):
        return {k: pour_json(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [pour_json(x) for x in v]
    return v


def main():
    ap = argparse.ArgumentParser(description="Écrit le fichier de rendu du TP 2, à déposer.")
    ap.add_argument("--modeles", default="tp2.modeles", help=argparse.SUPPRESS)   # pour essayer la commande
    ap.add_argument("--resultats", default=str(RACINE / "RESULTATS.md"), help=argparse.SUPPRESS)
    ap.add_argument("--dossier", default=str(RACINE), help=argparse.SUPPRESS)
    a = ap.parse_args()

    adresse, manques = verifie_resultats(Path(a.resultats))
    if manques:
        print("Le rendu n'est pas écrit, car RESULTATS.md n'est pas prêt.")
        for m in manques:
            print(f"  - {m}")
        sys.exit(1)

    module = importlib.import_module(a.modeles)
    source = Path(module.__file__)
    for nom in imports_hors_bibliotheque(source):
        print(f"Attention : {source.name} importe « {nom} ». Vos modèles doivent tenir dans ce fichier "
              "et n'employer que la bibliothèque standard, sans quoi ils ne tourneront pas chez l'enseignant.")

    print("Mesure du jeu de validation, puis du jeu de test…")
    app, val = donnees.mots("apprentissage"), donnees.mots("validation")
    validation = score.mesure_tout(module, app, val, score.lit_references())
    test = score.mesure_test(module)
    date = datetime.now().astimezone().isoformat(timespec="seconds")

    if validation["trigramme"]["controle"] != "conforme":
        print(f"Attention : le trigramme n'est pas conforme ({validation['trigramme']['controle']}). "
              "Le niveau 1 n'est pas fini.")
    for nom in ("bigramme", "trigramme"):
        if test[nom]["test"] is None:
            print(f"Attention : le {nom} n'a pas de perte de test ({test[nom]['remarque']}).")

    scores_md = [f"# Pertes de {adresse}", "", f"Mesurées le {date} par `python3 -m tp2.rendu`.", "",
                 "## Jeu de validation", "", score.tableau(validation, markdown=True), "",
                 "## Jeu de test", "", score.tableau_test(test, markdown=True)]
    scores_json = {"adresse": adresse, "date": date, "python": platform.python_version(), "modeles": a.modeles,
                   "choix": getattr(module, "CHOIX", None), "validation": validation, "test": test}

    fichier = Path(a.dossier) / nom_de_fichier(adresse)
    dossier = fichier.stem
    neuronal = RACINE / "tp2" / "neuronal.py"
    resultats_neuronal = RACINE / "neuronal.json"
    with zipfile.ZipFile(fichier, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(source, f"{dossier}/modeles.py")
        if neuronal.exists():
            z.write(neuronal, f"{dossier}/neuronal.py")
        if resultats_neuronal.exists():
            z.write(resultats_neuronal, f"{dossier}/neuronal.json")
        z.write(a.resultats, f"{dossier}/RESULTATS.md")
        z.writestr(f"{dossier}/scores.md", "\n".join(scores_md) + "\n")
        z.writestr(f"{dossier}/scores.json", json.dumps(pour_json(scores_json), ensure_ascii=False, indent=1) + "\n")

    print("\nJeu de test :\n")
    print(score.tableau_test(test))
    print(f"\nRendu écrit : {fichier.name}")
    print("Il contient modeles.py, neuronal.py, RESULTATS.md, les pertes des deux jeux"
          + (" et neuronal.json." if resultats_neuronal.exists() else "."))
    if DEPOT:
        print(f"Déposez ce fichier ici, avec le mot de passe donné en cours : {DEPOT}")
    else:
        print("Déposez ce fichier dans le dossier de dépôt dont l'énoncé donne le lien.")


if __name__ == "__main__":
    main()
