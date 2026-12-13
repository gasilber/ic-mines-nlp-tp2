"""La commande de score : la perte de vos modèles.

    python3 -m tp2.score                    les modèles sur le jeu de validation, pour plusieurs réglages
    python3 -m tp2.score --test             les réglages de CHOIX sur le jeu de test, une seule fois, à la fin
    python3 -m tp2.score --mots trigramme   douze mots tirés d'un modèle

Sur le jeu de validation, chaque modèle apprend sur le jeu d'apprentissage. Sur le jeu de test, il
apprend sur le jeu d'apprentissage et le jeu de validation réunis, avec le réglage choisi.

La perte est l'opposé de la moyenne des logarithmes népériens des probabilités que le modèle donne à
chaque caractère des mots mesurés, point final compris. La colonne « contrôle » dit si le modèle est
conforme : ses probabilités somment à 1 dans chaque contexte et ses pertes sont celles de la
correction, à 10⁻⁶ près.
"""

import argparse
import importlib
import json
import math
import random
from pathlib import Path

from . import donnees
from .donnees import BORD, CARACTERES

K = (0, 0.001, 0.01, 0.1, 1)            # les lissages par ajout de k
NS = (1, 2, 3, 4, 5, 6)                 # les longueurs des n-grammes du niveau 2
BETAS = (0.5, 1, 2, 5, 10)              # les poids de la table qui se replie
TOLERANCE = 1e-6
REFERENCES = donnees.DONNEES / "references.json"

# Pour chaque modèle : sa classe dans tp2/modeles.py, son niveau, ses réglages et celui qui sert
# au contrôle de la somme des probabilités.
MODELES = {
    "bigramme": {"classe": "Bigramme", "niveau": 1, "reglages": [{"k": k} for k in K]},
    "trigramme": {"classe": "Trigramme", "niveau": 1, "reglages": [{"k": k} for k in K]},
    "ngramme": {"classe": "NGramme", "niveau": 2, "reglages": [{"n": n, "k": k} for n in NS for k in K]},
    "repli": {"classe": "Repli", "niveau": 2, "reglages": [{"n": n, "beta": b} for n in NS for b in BETAS]},
}
NIVEAUX = {1: "Niveau 1", 2: "Niveau 2"}


def cle(reglage):
    """« k=0.01 » ou « n=3,beta=5 » : un réglage écrit comme clé de dictionnaire."""
    return ",".join(f"{nom}={valeur:g}" if isinstance(valeur, float) else f"{nom}={valeur}"
                    for nom, valeur in reglage.items())


def affiche(reglage):
    """« k = 0,01 » ou « n = 6, β = 10 » : un réglage écrit pour être lu."""
    return ", ".join(f"{'β' if nom == 'beta' else nom} = {valeur:g}".replace(".", ",") for nom, valeur in reglage.items())


def affiche_cle(k):
    """Le réglage d'une clé, écrit pour être lu : « n=3,k=0.01 » donne « n = 3, k = 0,01 »."""
    return ", ".join(f"{'β' if nom == 'beta' else nom} = {valeur}".replace(".", ",")
                     for nom, valeur in (x.split("=") for x in k.split(",")))


def exemples(mots, n):
    """Les exemples (contexte, suivant) des mots pour des n-grammes : le contexte a n - 1 caractères.
    Le début de chaque mot est bordé de n - 1 points, sa fin d'un point."""
    c = n - 1
    for mot in mots:
        cs = BORD * c + mot + BORD
        for i in range(c, len(cs)):
            yield cs[i - c:i], cs[i]


def entier(n):
    return f"{n:,}".replace(",", " ")


def nombre(x):
    return "inf" if x == math.inf else f"{x:.3f}".replace(".", ",")


def lissage_nul(modele):
    return getattr(modele, "k", None) == 0 or getattr(modele, "beta", None) == 0


def perte(modele, mots):
    """La perte du modèle sur les mots. Une probabilité nulle la rend infinie. Sans lissage, un
    contexte jamais vu, qui divise par zéro, compte aussi comme une probabilité nulle."""
    total, nb = 0.0, 0
    for contexte, suivant in exemples(mots, modele.n):
        try:
            p = modele.proba(contexte, suivant)
        except ZeroDivisionError:
            if lissage_nul(modele):
                return math.inf
            raise
        if not isinstance(p, (int, float)) or isinstance(p, bool):
            raise TypeError(f"proba({contexte!r}, {suivant!r}) rend {p!r} et non un nombre")
        if not 0 <= p <= 1 + 1e-12:
            raise ValueError(f"proba({contexte!r}, {suivant!r}) vaut {p}, hors de [0, 1]")
        if p == 0:
            return math.inf
        total -= math.log(p)
        nb += 1
    return total / nb


def construit(module, nom, reglage, mots):
    """Le modèle de la classe de `nom`, avec ce réglage, appris sur les mots."""
    classe = getattr(module, MODELES[nom]["classe"])
    modele = classe(**reglage)
    if modele.n != reglage.get("n", modele.n):
        raise ValueError(f"le modèle a n = {modele.n} au lieu de {reglage['n']}")
    resultat = modele.apprend(list(mots))
    return modele if resultat is None else resultat


def contextes_de_controle(n, mots_app, mots_val, nombre_max=300):
    """Des contextes vus au jeu de validation et un contexte que le jeu d'apprentissage ne montre pas."""
    vus = {c for c, _ in exemples(mots_app, n)}
    a_controler = sorted({c for c, _ in exemples(mots_val, n)})[:nombre_max]
    if n > 1:
        lettres = CARACTERES[1:]
        jamais = next(("".join(x) for x in ((a,) * (n - 1) for a in reversed(lettres))
                       if "".join(x) not in vus), None)
        if jamais:
            a_controler.append(jamais)
    return a_controler


def controle_somme(modele, contextes):
    """Le premier contexte dont les probabilités ne somment pas à 1, ou None."""
    for contexte in contextes:
        s = sum(modele.proba(contexte, c) for c in CARACTERES)
        if abs(s - 1) > 1e-9:
            return contexte, s
    return None


def message(e):
    return f"{type(e).__name__} : {e}".strip()


def mesure(module, nom, mots_app, mots_val, references=None):
    """Les pertes d'un modèle pour chacun de ses réglages et le résultat de son contrôle. Sans
    références, un modèle dont les probabilités somment à 1 reste « sans référence »."""
    r = {"pertes": {}, "controle": None, "detail": ""}
    reglages = MODELES[nom]["reglages"]
    for reglage in reglages:
        try:
            modele = construit(module, nom, reglage, mots_app)
            r["pertes"][cle(reglage)] = perte(modele, mots_val)
        except NotImplementedError:
            r["controle"] = "à écrire"
            return r
        except Exception as e:  # une erreur de l'élève ne doit pas arrêter le score
            r["pertes"][cle(reglage)] = None
            if r["controle"] is None:
                r["controle"], r["detail"] = "erreur", f"{affiche(reglage)} : {message(e)}"
    if r["controle"]:
        return r
    # La somme des probabilités, pour chaque longueur de contexte, avec k = 0,01 ou β = 1.
    for reglage in reglages:
        if reglage.get("k") != 0.01 and reglage.get("beta") != 1:
            continue
        try:
            modele = construit(module, nom, reglage, mots_app)
            faute = controle_somme(modele, contextes_de_controle(modele.n, mots_app, mots_val))
        except Exception as e:
            r["controle"], r["detail"] = "erreur", f"{affiche(reglage)} : {message(e)}"
            return r
        if faute:
            contexte, s = faute
            r["controle"] = "ne somme pas à 1"
            r["detail"] = f"{affiche(reglage)}, contexte {contexte!r} : la somme vaut {s:.6f}".replace(".", ",")
            return r
    r["controle"] = "sans référence"
    return juge(r, (references or {}).get(nom))


def juge(r, references):
    """Compare aux pertes de référence d'un modèle celles d'un modèle dont les probabilités somment à 1."""
    if r["controle"] != "sans référence" or not references:
        return r
    ecarts = [(k, v, references[k]) for k, v in r["pertes"].items() if k in references and not proches(v, references[k])]
    if ecarts:
        k, v, ref = ecarts[0]
        r["controle"] = "écart à la référence"
        r["detail"] = (f"{len(ecarts)} réglage(s) sur {len(r['pertes'])}, par exemple {affiche_cle(k)} : "
                       f"{nombre(v)} au lieu de {nombre(ref)}")
    else:
        r["controle"] = "conforme"
    return r


def proches(a, b):
    if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
        return False
    if math.isinf(a) or math.isinf(b):
        return a == b
    return abs(a - b) <= TOLERANCE


def lit_references():
    if not REFERENCES.exists():
        return None
    brut = json.loads(REFERENCES.read_text(encoding="utf-8"))
    return {nom: {k: (math.inf if v is None else v) for k, v in pertes.items()} for nom, pertes in brut.items()}


def references(module):
    """Les pertes de validation d'un module de référence, pour donnees/references.json. inf s'y écrit null."""
    app, val = donnees.mots("apprentissage"), donnees.mots("validation")
    sortie = {}
    for nom in MODELES:
        r = mesure(module, nom, app, val)
        if r["controle"] != "sans référence":
            raise SystemExit(f"la référence de {nom} n'est pas conforme : {r['controle']} {r['detail']}")
        sortie[nom] = {k: (None if math.isinf(v) else v) for k, v in r["pertes"].items()}
    return sortie


def mesure_tout(module, mots_app, mots_val, references=None):
    return {nom: mesure(module, nom, mots_app, mots_val, references) for nom in MODELES}


# ---------------------------------------------------------------- affichage

def ligne(cellules, largeurs):
    return "  ".join(c.ljust(l) if i == 0 else c.rjust(l) for i, (c, l) in enumerate(zip(cellules, largeurs)))


def tableau(resultats, markdown=False):
    """Les tableaux du jeu de validation, en texte ou en Markdown."""
    sorties = []
    for niveau in (1, 2):
        noms = [nom for nom in MODELES if MODELES[nom]["niveau"] == niveau]
        for nom in noms:
            r = resultats[nom]
            reglages = MODELES[nom]["reglages"]
            colonne = "beta" if "beta" in reglages[0] else "k"
            valeurs = sorted({g[colonne] for g in reglages})
            lignes_n = sorted({g.get("n") for g in reglages}, key=lambda x: (x is None, x))
            titre = f"{NIVEAUX[niveau]}, {nom}" + (f" : {r['controle']}" if r["controle"] else "")
            if r["detail"]:
                titre += f" ({r['detail']})"
            entete = [""] + [f"{'β' if colonne == 'beta' else 'k'} = {v:g}".replace(".", ",") for v in valeurs]
            corps = []
            if r["controle"] != "à écrire":
                for n in lignes_n:
                    cellules = [nom if n is None else f"n = {n}"]
                    for v in valeurs:
                        reglage = {"n": n, colonne: v} if n is not None else {colonne: v}
                        p = r["pertes"].get(cle(reglage))
                        cellules.append("erreur" if p is None else nombre(p))
                    corps.append(cellules)
            if markdown:
                bloc = [f"**{titre}**", ""]
                if corps:
                    bloc += [f"| {' | '.join(entete)} |", "|---" + "|---:" * len(valeurs) + "|"]
                    bloc += [f"| {' | '.join(c)} |" for c in corps]
                sorties.append("\n".join(bloc))
            else:
                largeurs = [max(len(x[i]) for x in [entete] + corps) for i in range(len(entete))]
                bloc = [titre]
                if corps:
                    bloc += ["  " + ligne(entete, largeurs)] + ["  " + ligne(c, largeurs) for c in corps]
                sorties.append("\n".join(bloc))
    return "\n\n".join(sorties)


# ---------------------------------------------------------------- le jeu de test

def reglage_choisi(module, nom):
    """Le réglage choisi dans CHOIX pour ce modèle. Il vaut None s'il n'est pas complet."""
    choix = getattr(module, "CHOIX", {}).get(nom) or {}
    attendus = [p for p in MODELES[nom]["reglages"][0]]
    if any(choix.get(p) is None for p in attendus):
        return None
    return {p: choix[p] for p in attendus}


def mesure_test(module):
    """La perte de chaque modèle sur le jeu de test, avec son réglage choisi, appris sur les jeux
    d'apprentissage et de validation réunis. Sa perte de validation, apprise sur le seul jeu
    d'apprentissage, est donnée à côté."""
    app, val, test = (donnees.mots(j) for j in donnees.JEUX)
    sortie = {}
    for nom in MODELES:
        reglage = reglage_choisi(module, nom)
        r = {"reglage": reglage, "validation": None, "test": None, "remarque": ""}
        if reglage is None:
            r["remarque"] = "réglage à choisir dans CHOIX"
        else:
            try:
                r["validation"] = perte(construit(module, nom, reglage, app), val)
                r["test"] = perte(construit(module, nom, reglage, app + val), test)
            except NotImplementedError:
                r["remarque"] = "à écrire"
            except Exception as e:
                r["remarque"] = f"erreur, {message(e)}"
        sortie[nom] = r
    return sortie


def tableau_test(resultats, markdown=False):
    entete = ["Modèle", "Réglage", "Validation", "Test", "Perplexité de test", "Remarque"]
    corps = []
    for nom, r in resultats.items():
        reglage = "-" if r["reglage"] is None else affiche(r["reglage"])
        val = "-" if r["validation"] is None else nombre(r["validation"])
        test = "-" if r["test"] is None else nombre(r["test"])
        perplexite = "-" if r["test"] is None or math.isinf(r["test"]) else nombre(math.exp(r["test"]))
        corps.append([nom, reglage, val, test, perplexite, r["remarque"]])
    if markdown:
        return "\n".join([f"| {' | '.join(entete)} |", "|---|---|---:|---:|---:|---|"]
                         + [f"| {' | '.join(c)} |" for c in corps])
    largeurs = [max(len(x[i]) for x in [entete] + corps) for i in range(len(entete))]
    return "\n".join([ligne(entete, largeurs)] + [ligne(c, largeurs) for c in corps])


# ---------------------------------------------------------------- les mots tirés

def tire_mot(modele, rnd, longueur_max=40):
    """Un mot tiré du modèle : à chaque pas, le caractère suivant est tiré selon les probabilités du
    contexte, jusqu'au point final."""
    contexte, sortie = BORD * (modele.n - 1), []
    while len(sortie) < longueur_max:
        poids = [modele.proba(contexte, c) for c in CARACTERES]
        c = rnd.choices(CARACTERES, weights=poids)[0]
        if c == BORD:
            break
        sortie.append(c)
        contexte = (contexte + c)[1:] if modele.n > 1 else ""
    return "".join(sortie)


def main():
    ap = argparse.ArgumentParser(description="La perte des modèles du TP 2.")
    ap.add_argument("--test", action="store_true", help="mesure le jeu de test, à ne faire qu'une fois, à la fin")
    ap.add_argument("--markdown", action="store_true", help="écrit les tableaux en Markdown")
    ap.add_argument("--mots", metavar="MODELE", choices=list(MODELES), help="tire des mots de ce modèle")
    ap.add_argument("--k", type=float, default=0.0, help="le lissage des mots tirés (0 par défaut, comme au cours 3)")
    ap.add_argument("--n", type=int, default=3, help="la longueur des n-grammes des mots tirés (3 par défaut)")
    ap.add_argument("--beta", type=float, default=1.0, help="le poids de la table qui se replie (1 par défaut)")
    ap.add_argument("--nombre", type=int, default=12, help="le nombre de mots tirés (12 par défaut)")
    ap.add_argument("--graine", type=int, default=2026, help="la graine du tirage (2026 par défaut)")
    ap.add_argument("--modeles", default="tp2.modeles", help="le module des modèles (tp2.modeles par défaut)")
    a = ap.parse_args()
    module = importlib.import_module(a.modeles)

    if a.mots:
        reglage = {"k": a.k} if a.mots in ("bigramme", "trigramme") else (
            {"n": a.n, "k": a.k} if a.mots == "ngramme" else {"n": a.n, "beta": a.beta})
        mots = donnees.mots("apprentissage") + donnees.mots("validation")
        rnd = random.Random(a.graine)
        try:
            modele = construit(module, a.mots, reglage, mots)
            tires = [tire_mot(modele, rnd) for _ in range(a.nombre)]
        except NotImplementedError:
            raise SystemExit(f"{MODELES[a.mots]['classe']} est à écrire, dans {a.modeles.replace('.', '/')}.py.")
        connus = set(donnees.tous_les_mots())
        print(f"{a.mots}, {affiche(reglage)}, appris sur les jeux d'apprentissage et de validation, graine {a.graine} :")
        print(", ".join(tires))
        print(f"mots du Code civil parmi eux : {', '.join(t for t in tires if t in connus) or 'aucun'}")
        return

    if a.test:
        print("Jeu de test : il ne sert qu'une fois, à la fin du TP, avec les réglages choisis sur le jeu de validation.")
        print("Chaque modèle apprend sur les jeux d'apprentissage et de validation réunis.\n")
        print(tableau_test(mesure_test(module), a.markdown))
        return

    app, val = donnees.mots("apprentissage"), donnees.mots("validation")
    n_car = sum(len(m) + 1 for m in val)
    print(f"Jeu de validation : {entier(len(val))} mots, {entier(n_car)} caractères à prédire. "
          f"Les modèles apprennent sur les {entier(len(app))} mots du jeu d'apprentissage.\n")
    print(tableau(mesure_tout(module, app, val, lit_references()), a.markdown))


if __name__ == "__main__":
    main()
