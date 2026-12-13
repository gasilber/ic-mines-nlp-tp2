"""Le relevé des rendus du TP 2 : relance le score sur le code de chaque élève.

    python3 outils/releve.py TP2.zip                     l'archive du dossier de dépôt, telle que le cloud la télécharge
    python3 outils/releve.py TP2.zip --liste eleves.txt  avec la liste des adresses attendues, une par ligne
    python3 outils/releve.py rendus/ --local             un dossier de rendus, sans conteneur

Pour chaque élève, le relevé garde le rendu le plus récent. Il vérifie RESULTATS.md, mesure les modèles
par comptage de l'élève dans un bac à sable, puis compare leurs pertes de validation à celles de la
correction hors du bac à sable. Le défi neuronal n'est pas relancé, car il demande PyTorch : le relevé
reprend ce que dit neuronal.json. Il écrit dans releve/, que git ignore parce qu'il contient les
adresses des élèves :

    releve.md              le tableau des élèves, puis la classe
    releve.csv             le contrôle, les réglages choisis et les pertes de test de chaque élève
    resultats.md           les RESULTATS.md de tous les élèves, à lire d'un trait
    rendus/tp2-<adresse>/  le rendu retenu pour chaque élève

Le code des élèves est exécuté. Par défaut, il tourne dans un conteneur Docker sans réseau, qui ne voit
que les mots, le code du paquet tp2 et les modèles de l'élève. Sur le Mac, lancez d'abord Colima
(`colima start`). Avec --local, il tourne directement sur la machine, avec vos droits.

Le TP est fait quand le trigramme de l'élève est conforme, que ses pertes de test sont mesurées pour le
bigramme et le trigramme et que les parties obligatoires de RESULTATS.md sont remplies.
"""

import argparse
import csv
import io
import json
import math
import os
import re
import secrets
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import zipfile
from collections import Counter
from datetime import datetime
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))
from tp2 import rendu, score  # noqa: E402

IMAGE = "python:3.12-slim"
TAILLE_MAX = 5_000_000                       # un fichier plus gros est ignoré
FICHIERS = {"modeles.py": "modeles", "neuronal.py": "neuronal", "RESULTATS.md": "resultats",
            "scores.json": "scores", "neuronal.json": "neuronal_json"}


# ---------------------------------------------------------------- lecture des rendus

def date_locale(horodatage):
    return datetime.fromtimestamp(horodatage).astimezone()


def archives(chemin, ignores):
    """Les rendus trouvés : (nom, octets, date du fichier) pour chaque .zip d'un dossier ou d'une archive."""
    p = Path(chemin)
    if p.is_dir():
        for f in sorted(p.rglob("*.zip")):
            if f.stat().st_size > TAILLE_MAX:
                ignores.append(f"{f.name} : plus de {TAILLE_MAX // 1_000_000} Mo")
            else:
                yield f.name, f.read_bytes(), date_locale(f.stat().st_mtime)
        return
    with zipfile.ZipFile(p) as z:
        membres = [i for i in z.infolist() if i.filename.lower().endswith(".zip") and not i.is_dir()]
        if not membres:                                     # l'archive est elle-même un rendu
            yield p.name, p.read_bytes(), date_locale(p.stat().st_mtime)
            return
        for i in membres:
            if i.file_size > TAILLE_MAX:
                ignores.append(f"{i.filename} : plus de {TAILLE_MAX // 1_000_000} Mo")
            else:
                yield Path(i.filename).name, z.read(i), datetime(*i.date_time).astimezone()


def adresse_du_nom(nom):
    """« tp2-prenom.nom@ecole.fr (2).zip » donne « prenom.nom@ecole.fr »."""
    return re.sub(r"^tp2-|(?:\s*\(\d+\))?\.zip$", "", nom, flags=re.I).strip().lower()


def lit_rendu(nom, octets, date_fichier):
    """Ce que contient un rendu, avec les problèmes qu'il pose."""
    r = {"fichier": nom, "date": date_fichier, "remarques": [], "declare": None, "adresse": adresse_du_nom(nom)}
    r.update({cle: None for cle in FICHIERS.values()})
    try:
        with zipfile.ZipFile(io.BytesIO(octets)) as z:
            for i in z.infolist():
                cle = FICHIERS.get(i.filename.rsplit("/", 1)[-1])
                if cle and i.file_size <= TAILLE_MAX:
                    r[cle] = z.read(i).decode("utf-8", errors="replace")
    except zipfile.BadZipFile:
        r["remarques"].append("L'archive est illisible.")
        return r
    adresses = {"le nom du fichier": r["adresse"]}
    if r["scores"]:
        try:
            s = json.loads(r["scores"])
            r["declare"] = s.get("test")
            r["date"] = datetime.fromisoformat(s["date"])
            adresses["scores.json"] = str(s.get("adresse", "")).lower()
        except (ValueError, KeyError, TypeError):
            r["remarques"].append("scores.json est illisible.")
    if r["resultats"]:
        adresse, _ = rendu.verifie_texte(r["resultats"])
        if adresse:
            adresses["RESULTATS.md"] = adresse
    r["candidates"] = [x for x in (adresses.get("RESULTATS.md"), adresses.get("scores.json"), r["adresse"]) if x]
    r["adresse"] = r["candidates"][0]
    if len(set(adresses.values())) > 1:
        r["remarques"].append("Les adresses diffèrent : " + ", ".join(f"{v} ({k})" for k, v in adresses.items()) + ".")
    for cle, fichier in (("modeles", "modeles.py"), ("resultats", "RESULTATS.md")):
        if r[cle] is None:
            r["remarques"].append(f"{fichier} manque.")
    return r


# ---------------------------------------------------------------- exécution des modèles

def verifie_docker(image):
    if subprocess.run(["docker", "info"], capture_output=True).returncode != 0:
        sys.exit("Docker ne répond pas. Lancez Colima (colima start) ou passez --local pour exécuter le code "
                 "des élèves sans conteneur, avec vos droits.")
    if subprocess.run(["docker", "image", "inspect", image], capture_output=True).returncode != 0:
        print(f"Téléchargement de l'image {image}…")
        subprocess.run(["docker", "pull", image], check=True)


def depuis_json(v):
    """Les résultats lus du bac à sable : « inf » redevient l'infini."""
    if v == "inf":
        return math.inf
    if isinstance(v, dict):
        return {k: depuis_json(x) for k, x in v.items()}
    if isinstance(v, list):
        return [depuis_json(x) for x in v]
    return v


def execute(source, local, delai, travail, image):
    """Les mesures des modèles d'un élève, avec un message quand elles n'ont pas pu se faire."""
    with tempfile.TemporaryDirectory(prefix="bac-", dir=travail) as tmp:
        t = Path(tmp)
        (t / "tp2").mkdir()
        for f in ("__init__.py", "donnees.py", "score.py"):
            shutil.copy(RACINE / "tp2" / f, t / "tp2" / f)
        (t / "tp2" / "modeles.py").write_text(source, encoding="utf-8")
        (t / "donnees").mkdir()
        for f in ("civil_mots.txt", "jeux.json"):
            shutil.copy(RACINE / "donnees" / f, t / "donnees" / f)
        shutil.copy(Path(__file__).with_name("releve_bac.py"), t / "bac.py")
        marque = "RELEVE-" + secrets.token_hex(8) + " "
        programme = ["-B", "-E", "-s", "bac.py", marque]
        nom = "releve-tp2-" + secrets.token_hex(4)
        if local:
            commande = [sys.executable] + programme
            env = {"PATH": os.environ.get("PATH", ""), "HOME": str(t), "LANG": "C.UTF-8", "PYTHONIOENCODING": "utf-8"}
        else:
            commande = ["docker", "run", "--rm", "--name", nom, "--network", "none", "--memory", "2g", "--cpus", "2",
                        "--pids-limit", "256", "--read-only", "--tmpfs", "/tmp", "-v", f"{t}:/tp:ro", "-w", "/tp",
                        image, "python"] + programme
            env = None
        try:
            p = subprocess.run(commande, cwd=t, env=env, capture_output=True, encoding="utf-8", errors="replace",
                               timeout=delai)
        except subprocess.TimeoutExpired:
            if not local:
                subprocess.run(["docker", "kill", nom], capture_output=True)
            return None, f"Les modèles dépassent le délai de {delai} s."
    for ligne in reversed(p.stdout.splitlines()):
        if ligne.startswith(marque):
            sortie = depuis_json(json.loads(ligne[len(marque):]))
            return (None, sortie["erreur"]) if "erreur" in sortie else (sortie, None)
    erreur = (p.stderr.strip().splitlines() or ["sans message"])[-1]
    return None, f"Les modèles se sont arrêtés sans résultat (code {p.returncode}) : {erreur}"


# ---------------------------------------------------------------- relevé

def releve_eleve(r, references, local, delai, travail, image):
    """Complète le rendu retenu d'un élève par ses mesures et son statut."""
    r["mesure"] = None
    if r["modeles"] is not None:
        mesure, erreur = execute(r["modeles"], local, delai, travail, image)
        if erreur:
            r["remarques"].append(erreur)
        if mesure is not None:
            for nom, resultat in mesure["validation"].items():
                score.juge(resultat, (references or {}).get(nom))
            r["mesure"] = mesure
    vides = []
    if r["resultats"] is not None:
        parties = rendu.parties(r["resultats"])
        vides = [t for t in rendu.PARTIES if not parties.get(t)]
        if vides:
            r["remarques"].append("RESULTATS.md : " + rendu.enumere([f"« {t} »" for t in vides])
                                  + (" est vide." if len(vides) == 1 else " sont vides."))
    conforme = sans_test = False
    if r["mesure"]:
        tri = r["mesure"]["validation"]["trigramme"]
        conforme = tri["controle"] == "conforme"
        if not conforme:
            r["remarques"].append(f"Trigramme : {tri['controle']}" + (f" ({tri['detail']})." if tri["detail"] else "."))
        sans_test = [nom for nom in ("bigramme", "trigramme") if not est_nombre(r["mesure"]["test"][nom]["test"])]
        if sans_test:
            r["remarques"].append("Pas de perte de test pour " + rendu.enumere(sans_test) + ".")
        if r["declare"]:
            ecarts = [nom for nom, t in r["mesure"]["test"].items()
                      if not score.proches(depuis_json((r["declare"].get(nom) or {}).get("test")), t["test"])
                      and (t["test"] is not None or (r["declare"].get(nom) or {}).get("test") is not None)]
            if ecarts:
                r["remarques"].append("La perte de test recalculée diffère de celle du rendu pour "
                                      + rendu.enumere(ecarts) + ".")
    r["defi"] = lit_neuronal(r)
    r["fait"] = conforme and not sans_test and r["resultats"] is not None and not vides


def est_nombre(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def lit_neuronal(r):
    """Ce que dit neuronal.json : les pertes de validation et de test et le nombre de paramètres."""
    if not r.get("neuronal_json"):
        return None
    try:
        d = json.loads(r["neuronal_json"])
        return {"validation": (d.get("validation") or {}).get("perte"), "test": (d.get("test") or {}).get("perte"),
                "parametres": (d.get("test") or d.get("validation") or {}).get("parametres")}
    except (ValueError, AttributeError):
        r["remarques"].append("neuronal.json est illisible.")
        return None


def eleves_ont(n):
    return f"{n} élève a" if n == 1 else f"{n} élèves ont"


def nombre(x):
    return score.nombre(x) if est_nombre(x) or x == math.inf else ""


def choix(e, nom):
    reglage = ((e.get("mesure") or {}).get("test") or {}).get(nom, {}).get("reglage")
    return score.affiche(reglage) if reglage else ""


def test_de(e, nom):
    return ((e.get("mesure") or {}).get("test") or {}).get(nom, {}).get("test")


def controle(e, nom):
    return ((e.get("mesure") or {}).get("validation") or {}).get(nom, {}).get("controle", "")


def niveau_2(e):
    """Le meilleur modèle conforme du niveau 2 et sa perte de test."""
    meilleurs = [(test_de(e, nom), nom) for nom in ("ngramme", "repli")
                 if controle(e, nom) == "conforme" and est_nombre(test_de(e, nom))]
    if not meilleurs:
        return ""
    t, nom = min(meilleurs)
    return f"{nom} ({choix(e, nom)}) : {nombre(t)}"


def mediane(xs):
    xs = [x for x in xs if est_nombre(x)]
    return statistics.median(xs) if xs else None


def ecrit_releve(eleves, sortie, n_rendus, local, ignores):
    """releve.md, releve.csv, resultats.md et rendus/."""
    lignes = ["# Relevé du TP 2", "",
              f"Relevé fait le {datetime.now().astimezone():%d/%m/%Y à %H:%M} sur {n_rendus} rendus de "
              f"{sum(1 for e in eleves if e.get('fichier'))} élèves, "
              + ("sans conteneur." if local else "dans un conteneur Docker sans réseau."),
              f"{eleves_ont(sum(1 for e in eleves if e.get('fait')))} fait le TP. Le TP est fait quand le trigramme "
              "de l'élève est conforme, que les pertes de test du bigramme et du trigramme sont mesurées et que les "
              "parties obligatoires de RESULTATS.md sont remplies.", ""]
    if ignores:
        lignes += ["Fichiers ignorés : " + ", ".join(ignores) + ".", ""]
    lignes += ["## Les élèves", "",
               "Les pertes sont celles du jeu de test, avec les réglages choisis par l'élève. Le niveau 2 donne "
               "le meilleur de ses modèles conformes. Le défi reprend la perte de test de neuronal.json, que le "
               "relevé ne recalcule pas.", "",
               "| Élève | Rendu le | Fait | Trigramme | Bigramme choisi | Trigramme choisi | Test bigramme | "
               "Test trigramme | Niveau 2, test | Défi, test | Remarques |",
               "|---|---|---|---|---|---|---:|---:|---|---:|---|"]
    for e in eleves:
        date = f"{e['date']:%d/%m %H:%M}" if e.get("date") else ""
        defi = e.get("defi") or {}
        cellules = [e["adresse"], date, "oui" if e.get("fait") else "non", controle(e, "trigramme"),
                    choix(e, "bigramme"), choix(e, "trigramme"), nombre(test_de(e, "bigramme")),
                    nombre(test_de(e, "trigramme")), niveau_2(e),
                    nombre(defi.get("test")) + (f" ({defi['parametres']} param.)" if defi.get("test") and defi.get("parametres") else ""),
                    " ".join(e["remarques"]).replace("|", "/")]
        lignes.append("| " + " | ".join(cellules) + " |")

    mesures = [e for e in eleves if e.get("mesure")]
    lignes += ["", "## La classe", "", f"Les modèles de {len(mesures)} élèves ont tourné.", ""]
    for nom in score.MODELES:
        conformes = [e for e in mesures if controle(e, nom) == "conforme"]
        tests = [test_de(e, nom) for e in conformes]
        choisis = Counter(choix(e, nom) for e in conformes if choix(e, nom))
        lignes.append(f"- **{nom}** : {len(conformes)} conforme(s)"
                      + (f", perte de test médiane {nombre(mediane(tests))}" if mediane(tests) is not None else "")
                      + (". Réglages choisis : " + ", ".join(f"{c} ({n})" for c, n in choisis.most_common())
                         if choisis else "") + ".")
    defis = [e["defi"] for e in eleves if e.get("defi") and est_nombre(e["defi"].get("test"))]
    lignes.append(f"- **défi** : {len(defis)} perte(s) de test déclarée(s)"
                  + (f", médiane {nombre(mediane([d['test'] for d in defis]))}" if defis else "") + ".")
    (sortie / "releve.md").write_text("\n".join(lignes) + "\n", encoding="utf-8")

    with open(sortie / "releve.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["adresse", "date", "depots", "fait"]
                   + [f"{nom}:{x}" for nom in score.MODELES for x in ("controle", "choix", "test")]
                   + ["defi:validation", "defi:test", "defi:parametres", "remarques"])
        for e in eleves:
            defi = e.get("defi") or {}
            valeurs = []
            for nom in score.MODELES:
                t = test_de(e, nom)
                valeurs += [controle(e, nom), choix(e, nom), round(t, 6) if est_nombre(t) else ""]
            w.writerow([e["adresse"], e["date"].isoformat() if e.get("date") else "", e.get("depots", 0),
                        "oui" if e.get("fait") else "non"] + valeurs
                       + [defi.get("validation", ""), defi.get("test", ""), defi.get("parametres", ""),
                          " ".join(e["remarques"])])

    textes = ["# Les RESULTATS.md du TP 2", ""]
    for e in eleves:
        if e.get("resultats"):
            corps = rendu.sans_commentaires(e["resultats"])
            corps = re.sub(r"(?m)^# .*\n?", "", corps)
            corps = re.sub(r"(?m)^Adresse électronique\s*:.*\n?", "", corps)
            corps = re.sub(r"(?m)^(##+)", r"#\1", corps)
            corps = re.sub(r"\n[ \t]*(?:\n[ \t]*)+\n", "\n\n", corps)
            textes += [f"## {e['adresse']}", "", corps.strip(), ""]
    (sortie / "resultats.md").write_text("\n".join(textes) + "\n", encoding="utf-8")

    for e in eleves:
        if e.get("fichier"):
            dossier = sortie / "rendus" / Path(rendu.nom_de_fichier(e["adresse"])).stem
            dossier.mkdir(parents=True, exist_ok=True)
            for fichier, cle in FICHIERS.items():
                if e.get(cle) is not None:
                    (dossier / fichier).write_text(e[cle], encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="Relance le score sur les rendus du TP 2.")
    ap.add_argument("rendus", help="l'archive du dossier de dépôt, une archive de rendu ou un dossier de rendus")
    ap.add_argument("--liste", help="un fichier des adresses attendues, une par ligne")
    ap.add_argument("--sortie", default=str(RACINE / "releve"), help="le dossier du relevé (releve/ par défaut)")
    ap.add_argument("--local", action="store_true", help="exécute le code des élèves sans conteneur, avec vos droits")
    ap.add_argument("--delai", type=int, default=300, help="le temps laissé aux modèles de chaque élève, en secondes")
    ap.add_argument("--image", default=IMAGE, help=f"l'image Docker ({IMAGE} par défaut)")
    a = ap.parse_args()

    if not a.local:
        verifie_docker(a.image)
    references = score.lit_references()
    if references is None:
        sys.exit("donnees/references.json manque : lancez d'abord outils/prepare.py avec la correction.")
    sortie = Path(a.sortie)
    if (sortie / "rendus").exists():
        shutil.rmtree(sortie / "rendus")
    sortie.mkdir(parents=True, exist_ok=True)
    travail = sortie / ".bac"                  # sous le dossier personnel, que Colima partage avec ses conteneurs
    travail.mkdir(exist_ok=True)

    ignores = []
    rendus = [lit_rendu(*x) for x in archives(a.rendus, ignores)]
    attendues = None
    if a.liste:
        attendues = {l.strip().lower() for l in Path(a.liste).read_text(encoding="utf-8").splitlines()
                     if l.strip() and not l.lstrip().startswith("#")}
        for r in rendus:                       # une faute de frappe dans une adresse ne perd pas le rendu
            r["adresse"] = next((x for x in r.get("candidates", []) if x in attendues), r["adresse"])
    par_eleve = {}
    for r in rendus:
        par_eleve.setdefault(r["adresse"], []).append(r)
    eleves = []
    for adresse, liste in par_eleve.items():
        liste.sort(key=lambda r: r["date"])
        retenu = liste[-1]
        retenu["depots"] = len(liste)
        if len(liste) > 1:
            retenu["remarques"].insert(0, f"{len(liste)} dépôts, le plus récent est retenu.")
        eleves.append(retenu)

    if attendues is not None:
        for e in eleves:
            if e["adresse"] not in attendues:
                e["remarques"].append("L'adresse n'est pas dans la liste.")
        eleves += [{"adresse": x, "remarques": ["Pas de rendu."], "date": None}
                   for x in sorted(attendues - set(par_eleve))]
    eleves.sort(key=lambda e: e["adresse"])

    a_relever = [e for e in eleves if e.get("fichier")]
    for k, e in enumerate(a_relever, 1):
        debut = time.monotonic()
        releve_eleve(e, references, a.local, a.delai, travail, a.image)
        print(f"[{k}/{len(a_relever)}] {e['adresse']} : {'fait' if e['fait'] else 'pas fait'} "
              f"({time.monotonic() - debut:.1f} s)")
    shutil.rmtree(travail, ignore_errors=True)

    ecrit_releve(eleves, sortie, len(rendus), a.local, ignores)
    n = sum(1 for e in eleves if e.get("fait"))
    print(f"\n{n} élève{'s' if n > 1 else ''} sur {len(eleves)} {'ont' if n > 1 else 'a'} fait le TP. "
          f"Le relevé est dans {sortie}/releve.md.")


if __name__ == "__main__":
    main()
