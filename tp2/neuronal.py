"""Le défi : un trigramme neuronal, écrit en PyTorch.

    python3 -m tp2.neuronal           apprend sur le jeu d'apprentissage, mesure sur le jeu de validation
    python3 -m tp2.neuronal --test    apprend sur les jeux d'apprentissage et de validation réunis,
                                      mesure sur le jeu de test, une seule fois, à la fin

Il faut PyTorch (voir l'énoncé). Le chargement des exemples et la boucle d'entraînement sont écrits.
Vous écrivez le modèle : ses paramètres dans __init__ et le calcul de ses logits dans forward. Les
réglages de l'entraînement sont dans REGLAGES : choisissez-les sur le jeu de validation.

La commande écrit ses résultats dans neuronal.json, à la racine du dépôt. Le rendu le joint.
"""

import argparse
import importlib
import json
import sys
from datetime import datetime
from pathlib import Path

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    sys.exit("PyTorch n'est pas installé : voir « Le défi » dans l'énoncé.")

from tp2 import donnees

RACINE = Path(__file__).resolve().parents[1]
RESULTATS = RACINE / "neuronal.json"
GRAINE = 2026
CONTEXTE = 2      # le nombre de caractères lus par le modèle

# Les réglages de l'entraînement : le nombre d'époques (passages sur tous les exemples), la taille
# d'un lot et le pas d'apprentissage d'Adam.
REGLAGES = {"epoques": 10, "lot": 256, "pas": 0.01}


def tenseurs(mots, contexte=CONTEXTE):
    """Les exemples des mots. X donne les numéros des caractères du contexte, de forme (exemples,
    contexte), et Y le numéro du caractère suivant, de forme (exemples,). Le point a le numéro 0 :
    le mot « juge » donne les contextes (0, 0), (0, j), (j, u), (u, g) et (g, e)."""
    numero = {c: i for i, c in enumerate(donnees.CARACTERES)}
    xs, ys = [], []
    for mot in mots:
        cs = [0] * contexte + [numero[c] for c in mot] + [0]
        for i in range(contexte, len(cs)):
            xs.append(cs[i - contexte:i])
            ys.append(cs[i])
    return torch.tensor(xs), torch.tensor(ys)


class TrigrammeNeuronal(nn.Module):
    """Les logits du caractère suivant, à partir des numéros des deux caractères qui le précèdent."""

    def __init__(self, V=donnees.V):
        super().__init__()
        # À écrire : les paramètres du modèle, créés avec nn.Parameter, nn.Embedding ou nn.Linear.
        # Une couche dont l'entrée est codée en one-hot ne fait que lire une ligne de ses poids :
        # nn.Embedding fait cette lecture sans multiplication, comme embed dans le cours.

    def forward(self, x):
        """x : les contextes d'un lot, un tenseur d'entiers de forme (lot, 2).
        Rend les logits du caractère suivant, un tenseur de forme (lot, V)."""
        raise NotImplementedError


def nombre(x):
    return f"{x:.3f}".replace(".", ",")


@torch.no_grad()
def perte(modele, X, Y):
    """La perte moyenne du modèle sur les exemples (X, Y) : l'entropie croisée de ses logits."""
    modele.eval()
    return F.cross_entropy(modele(X), Y).item()


def entraine(modele, X, Y, Xv=None, Yv=None, epoques=10, lot=256, pas=0.01, graine=GRAINE):
    """Entraîne le modèle par lots tirés dans le désordre, avec Adam. Affiche la perte après chaque
    époque, sur les exemples appris et, s'ils sont donnés, sur les exemples (Xv, Yv)."""
    g = torch.Generator().manual_seed(graine)
    opt = torch.optim.Adam(modele.parameters(), lr=pas)
    courbe = []
    for epoque in range(1, epoques + 1):
        modele.train()
        ordre = torch.randperm(len(X), generator=g)
        for i in range(0, len(X), lot):
            indices = ordre[i:i + lot]
            loss = F.cross_entropy(modele(X[indices]), Y[indices])
            opt.zero_grad()
            loss.backward()
            opt.step()
        point = {"epoque": epoque, "apprentissage": perte(modele, X, Y)}
        texte = f"époque {epoque:>3} : apprentissage {nombre(point['apprentissage'])}"
        if Xv is not None:
            point["mesure"] = perte(modele, Xv, Yv)
            texte += f", mesure {nombre(point['mesure'])}"
        print(texte)
        courbe.append(point)
    return courbe


def trigramme_compte(jeu_appris, jeu_mesure):
    """La perte du trigramme compté de tp2/modeles.py avec le k de CHOIX, pour comparer, ou None."""
    try:
        from tp2 import score
        modeles = importlib.import_module("tp2.modeles")
        k = modeles.CHOIX["trigramme"]["k"]
        if k is None:
            return None
        return k, score.perte(modeles.Trigramme(k).apprend(jeu_appris), jeu_mesure)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser(description="Entraîne et mesure le trigramme neuronal du TP 2.")
    ap.add_argument("--test", action="store_true", help="mesure le jeu de test, à ne faire qu'une fois, à la fin")
    ap.add_argument("--modele", default="tp2.neuronal", help=argparse.SUPPRESS)   # pour essayer la correction
    a = ap.parse_args()
    module = importlib.import_module(a.modele)

    app, val, test = (donnees.mots(j) for j in donnees.JEUX)
    jeu_appris, jeu_mesure, nom = (app + val, test, "test") if a.test else (app, val, "validation")
    X, Y = tenseurs(jeu_appris)
    Xm, Ym = tenseurs(jeu_mesure)

    torch.manual_seed(GRAINE)
    modele = module.TrigrammeNeuronal()
    n_parametres = sum(p.numel() for p in modele.parameters())
    try:
        modele(X[:2])
    except NotImplementedError:
        sys.exit("TrigrammeNeuronal est à écrire, dans tp2/neuronal.py.")
    if n_parametres == 0:
        sys.exit("TrigrammeNeuronal n'a pas de paramètres : créez-les dans __init__.")

    reglages = getattr(module, "REGLAGES", REGLAGES)
    if a.test:
        print("Jeu de test : il ne sert qu'une fois, à la fin, avec les réglages choisis sur le jeu de validation.")
    print(f"{n_parametres} paramètres, {len(X)} exemples appris et {len(Xm)} exemples mesurés ({nom}). "
          f"Réglages : {reglages}.")
    print(f"avant l'apprentissage : apprentissage {nombre(perte(modele, X, Y))}, mesure {nombre(perte(modele, Xm, Ym))}")
    courbe = entraine(modele, X, Y, Xm, Ym, **reglages)
    final = courbe[-1]["mesure"]
    print(f"\nperte finale sur le jeu de {nom} : {nombre(final)}")
    compte = trigramme_compte(jeu_appris, jeu_mesure)
    if compte:
        k = format(compte[0], "g").replace(".", ",")
        print(f"trigramme compté de tp2/modeles.py, k = {k}, même jeu : {nombre(compte[1])}")

    resultats = json.loads(RESULTATS.read_text(encoding="utf-8")) if RESULTATS.exists() else {}
    resultats[nom] = {"date": datetime.now().astimezone().isoformat(timespec="seconds"),
                      "parametres": n_parametres, "reglages": reglages, "perte": final, "courbe": courbe,
                      "trigramme_compte": compte[1] if compte else None}
    RESULTATS.write_text(json.dumps(resultats, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"résultats écrits dans {RESULTATS.name}")


if __name__ == "__main__":
    main()
