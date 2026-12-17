# TP 2 : du bigramme au trigramme

Au cours n°3, nous avons construit un bigramme par comptage sur les mots du Code civil : il prédit chaque caractère d'un mot d'après le caractère qui le précède. Dans ce TP, vous allongez le contexte à deux caractères avec un trigramme, puis vous mesurez ce que le modèle y gagne. Vous écrirez le trigramme, puis vous choisirez son lissage sur un jeu de validation. Sa perte et celle du bigramme seront enfin mesurées, une seule fois, sur un jeu de test.

Le TP a trois niveaux :

- **Le niveau 1** est l'attente minimale. Vous écrirez le trigramme par comptage, vous choisirez son lissage et vous comparerez sa perte de test à celle du bigramme, qui est écrit en exemple.
- **Le niveau 2** est pour aller plus loin. Le trigramme y est généralisé à des contextes de toute longueur, puis à une table qui se replie sur le contexte plus court quand le contexte long est rare.
- **Le défi** est un trigramme neuronal, écrit en PyTorch.

Le TP est fait quand vous avez rendu le fichier produit par `python3 -m tp2.rendu`, avec un trigramme conforme et votre fichier `RESULTATS.md` (voir « Ce que vous rendrez »). Les assistants de programmation sont permis, mais fortement déconseillés : vous apprendrez moins de choses.

## Installer

Les niveaux 1 et 2 ne demandent que Python 3.9 ou une version plus récente, sans autre paquet. Le défi demande PyTorch (voir « Le défi »). Les commandes se lancent depuis la racine du dépôt.

```bash
git clone https://github.com/gasilber/ic-mines-nlp-tp2
cd ic-mines-nlp-tp2
python3 -m tp2.score
```

La dernière commande affiche les pertes du bigramme, qui est écrit en exemple. Les autres modèles y sont « à écrire ».

## Les données

`donnees/civil_mots.txt` contient les 7 223 mots du Code civil, une fois chacun, en minuscules. Ce sont les mots du cours n°3. Ils s'écrivent avec 40 caractères : les lettres, les lettres accentuées, l'apostrophe et le trait d'union. Le point borde chaque mot, au début et à la fin, ce qui fait 41 caractères en tout.

Les mots sont répartis en trois jeux, tirés au hasard :

- **Le jeu d'apprentissage** compte 5 851 mots. Les modèles y comptent leurs exemples.
- **Le jeu de validation** compte 650 mots. Il sert à choisir le lissage, en comparant les pertes de plusieurs réglages.
- **Le jeu de test** compte 722 mots. Il sert à mesurer une seule fois, à la fin, les réglages choisis. **Ne vous en servez pas avant**.

Le jeu de test est formé des 722 mots tenus à part du cours n°3. Les jeux d'apprentissage et de validation réunis sont ses 6 501 mots d'apprentissage.

```python
from tp2 import donnees

mots = donnees.mots("apprentissage")   # la liste des 5 851 mots
donnees.CARACTERES                     # les 41 caractères, le point en premier
```

`python3 -m tp2.donnees` affiche la taille des jeux et les 41 caractères. `python3 -m tp2.donnees validation` affiche les mots du jeu de validation.

## Les modèles

`tp2/modeles.py` contient une classe par modèle. Un modèle reçoit les n − 1 caractères qui précèdent et donne la probabilité du caractère suivant, où n est la longueur de ses n-grammes. Chaque classe a trois éléments.

- **L'attribut `n`** vaut 2 pour le bigramme et 3 pour le trigramme.
- **`apprend(mots)`** compte les exemples des mots et rend le modèle lui-même (`return self`).
- **`proba(contexte, suivant)`** rend la probabilité P(suivant | contexte). Le contexte est une chaîne de n − 1 caractères et `suivant` est l'un des 41 caractères.

Le début de chaque mot est bordé de n − 1 points et sa fin d'un seul. Voici les exemples que donne le mot « juge » :

| Modèle | Exemples (contexte, suivant) |
|---|---|
| bigramme | (., j), (j, u), (u, g), (g, e), (e, .) |
| trigramme | (.., j), (.j, u), (ju, g), (ug, e), (ge, .) |

Le lissage par ajout de k est celui du cours : chaque case de la table reçoit k exemples de plus avant que sa ligne soit divisée par sa somme. Avec N[x, y] le nombre d'exemples où y suit le contexte x et N[x] le nombre d'exemples de contexte x, la probabilité vaut

```
P(y | x) = (N[x, y] + k) / (N[x] + 41 k)
```

Un contexte sans exemple reçoit ainsi la loi uniforme, 1/41 pour chaque caractère. Voici le bigramme, écrit en exemple.

```python
class Bigramme:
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
        return (self.comptes[contexte, suivant] + self.k) / (self.totaux[contexte] + self.k * len(CARACTERES))
```

Un `Counter` rend 0 pour une clé qu'il ne contient pas. Pour essayer un modèle dans un interpréteur, rechargez le module après chaque modification du fichier :

```python
import importlib
from tp2 import donnees, modeles

m = modeles.Bigramme(k=0.01).apprend(donnees.mots("apprentissage"))
m.proba("q", "u")
importlib.reload(modeles)
```

## Mesurer

```bash
python3 -m tp2.score                     # les pertes du jeu de validation, pour plusieurs réglages
python3 -m tp2.score --mots trigramme    # douze mots tirés du trigramme
python3 -m tp2.score --test              # les réglages choisis, sur le jeu de test, une seule fois à la fin
```

La perte est celle du cours : l'opposé de la moyenne des logarithmes népériens des probabilités que le modèle donne à chaque caractère des mots mesurés, point final compris. Plus elle est basse, mieux le modèle prédit. Sur le jeu de validation, chaque modèle est appris sur le jeu d'apprentissage. Le tableau donne sa perte pour k = 0, 0,001, 0,01, 0,1 et 1.

La ligne de titre de chaque modèle donne sa conformité :

- **« à écrire »** : la classe lève encore `NotImplementedError`.
- **« erreur »** : la classe lève une autre exception, dont le message est donné.
- **« ne somme pas à 1 »** : dans un contexte, les probabilités des 41 caractères ne somment pas à 1.
- **« écart à la référence »** : les probabilités somment à 1, mais les pertes diffèrent de celles de la correction. Le plus souvent, les exemples ne sont pas bordés comme dans l'énoncé.
- **« conforme »** : les probabilités somment à 1 et les pertes sont celles de la correction, à 10⁻⁶ près.

Quand votre trigramme est conforme, choisissez son k sur le jeu de validation, puis celui du bigramme. Écrivez-les dans `CHOIX`, en tête de `tp2/modeles.py`. Mesurez enfin le jeu de test :

```bash
python3 -m tp2.score --test
```

Pour le jeu de test, chaque modèle est appris sur les jeux d'apprentissage et de validation réunis, avec le k choisi. Le tableau donne aussi la perplexité, l'exponentielle de la perte : un tirage au hasard parmi ce nombre de caractères aurait la même perte. Ne changez plus vos choix après cette mesure. La perte d'un réglage corrigé d'après le jeu de test ne mesure plus ce qu'il donnerait sur des mots nouveaux.

`--mots` tire des mots d'un modèle, sans lissage par défaut, comme au cours n°3. Le modèle est appris sur les jeux d'apprentissage et de validation réunis. Avec la graine 2026, le bigramme donne les douze mots de la diapositive du cours. `--k`, `--graine` et `--nombre` changent le lissage, la graine et le nombre de mots.

## Le niveau 2

**Les n-grammes.** La classe `NGramme(n, k)` généralise le trigramme à toute longueur n ≥ 1. Pour n = 1, le contexte est la chaîne vide et le modèle ne contient que la fréquence de chaque caractère. Le tableau donne ses pertes de validation pour n allant de 1 à 6. Choisissez n et k sur le jeu de validation et écrivez-les dans `CHOIX`.

**La table qui se replie.** Quand le contexte s'allonge, la plupart des contextes deviennent rares ou absents. Le lissage par ajout de k leur donne alors une loi presque uniforme. La classe `Repli(n, beta)` les renvoie plutôt à la table du contexte plus court. Notons x' le contexte x privé de son premier caractère et `P_c` la table à c caractères de contexte :

```
P_c(y | x) = (N[x, y] + β P_{c-1}(y | x')) / (N[x] + β)
```

La récurrence descend jusqu'à c = 0, le contexte vide, dont la table se replie sur la loi uniforme : `P_{-1}(y) = 1/41`. Pour n = 4 et le contexte « .ju », les contextes plus courts sont « ju », « u » et la chaîne vide. Chaque longueur a sa table de comptes, bordée de c points au début des mots. L'ajout de k est le cas où `P_{c-1}` est la loi uniforme, avec β = 41 k. Choisissez n et β sur le jeu de validation.

Le MLP du cours n°3, avec trois caractères de contexte, donnait 1,849 sur le jeu de test. Le meilleur modèle du niveau 2 fait-il mieux ?

## Le défi : un trigramme neuronal

Le défi demande PyTorch. Installez-le dans un environnement virtuel :

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch                                                       # sur macOS
pip install torch --index-url https://download.pytorch.org/whl/cpu      # sur Linux et Windows, sans carte graphique
```

Sous Windows, l'environnement s'active avec `.venv\Scripts\activate`. Relancez l'activation dans chaque nouveau terminal.

`tp2/neuronal.py` donne le chargement des exemples en tenseurs et la boucle d'entraînement. Il reste à écrire la classe `TrigrammeNeuronal` : ses paramètres dans `__init__` et le calcul de ses logits dans `forward`. Le modèle reçoit un lot de contextes, un tenseur d'entiers de forme (lot, 2). Il rend les logits du caractère suivant, de forme (lot, 41). Le point a le numéro 0 et le caractère `CARACTERES[i]` le numéro i.

```bash
python3 -m tp2.neuronal           # apprend sur le jeu d'apprentissage et mesure le jeu de validation
python3 -m tp2.neuronal --test    # apprend sur les deux premiers jeux et mesure le jeu de test, une fois à la fin
```

**Pourquoi le *one-hot*.** Ces numéros ne se donnent pas tels quels à une couche. Avec le numéro du caractère pour entrée, chaque logit serait une droite de ce numéro : le score de `u` ne pourrait pas être fort après `q` sans l'être aussi après `p` ou `r`, ses voisins dans la numérotation. Le codage *one-hot* donne au caractère 41 nombres, un 1 à sa place et des 0 ailleurs. Chaque caractère a ainsi ses propres poids et aucun n'est plus proche d'un autre. Le produit de ce vecteur par la matrice des poids est la ligne du caractère : on lit donc cette ligne sans faire le produit, comme `embed` dans le cours. C'est ce que fait `nn.Embedding`. Voyez la diapositive « Coder un caractère : le one-hot » du cours 3. Ce que coûterait le numéro est mesuré dans le notebook du cours.

Commencez par prolonger le bigramme neuronal du cours. C'est une couche de 41 neurones, sans biais ni activation, dont l'entrée est le caractère courant codé en *one-hot*. Donnez-lui pour entrée les deux caractères du contexte, codés chacun en *one-hot* et mis bout à bout : 82 nombres, dont deux valent 1. Ses poids forment alors deux tables de 41 × 41, une par position du contexte, toutes deux parties de zéro. Ses logits sont la somme d'une ligne de chacune. Comparez sa perte à celle de votre trigramme compté et expliquez l'écart : que ce modèle ne peut-il pas représenter ? Essayez ensuite un modèle sans ce défaut : une couche dont l'entrée code en *one-hot* le couple des deux caractères (41 × 41 = 1 681 nombres, donc une ligne de logits par couple) ou le MLP du cours avec deux caractères de contexte, dont la couche cachée et son tanh mélangent les deux caractères. Les réglages de l'entraînement sont dans `REGLAGES` : choisissez-les sur le jeu de validation. La commande écrit ses résultats dans `neuronal.json`, qui est joint au rendu.

## Ce que vous rendrez

La date et l'heure limite de rendu de vos résultats est le **18/12/2026 à 9h00 AoE**.

Vous rendrez un seul fichier, produit par la commande `python3 -m tp2.rendu`. Avant de la lancer, remplissez `RESULTATS.md`, à la racine du dépôt. Ses commentaires donnent la consigne de chaque partie.

- **Votre adresse électronique de l'école** va sur la ligne « Adresse électronique : ». Elle donne son nom au fichier de rendu.
- **Le trigramme contre le bigramme.** Donnez les k choisis, le jeu qui a servi à les choisir et les pertes de test. Dites ce que le trigramme gagne et d'où vient ce gain.
- **Le lissage.** Expliquez pourquoi la perte est infinie sans lissage et pourquoi un grand k nuit plus au trigramme qu'au bigramme.
- **Des mots tirés.** Comparez les mots tirés des deux modèles.
- **L'assistant de programmation.** Dites ce que vous lui avez demandé et ce que vous avez vérifié vous-même. Écrivez « aucun » si vous n'en avez pas employé (bravo !).

La partie « Pour aller plus loin » est facultative : elle reçoit le niveau 2 et le défi.

```bash
python3 -m tp2.rendu
```

La commande vérifie que `RESULTATS.md` est rempli. Elle mesure vos modèles sur les deux jeux, puis écrit à la racine du dépôt le fichier `tp2-<votre adresse>.zip`. Ce fichier contient `tp2/modeles.py`, `tp2/neuronal.py`, `RESULTATS.md`, les pertes des deux jeux et, si vous avez fait le défi, `neuronal.json`. Vous n'avez donc pas à recopier les tableaux. Vos modèles par comptage doivent tenir dans `tp2/modeles.py` et ne dépendre que de la bibliothèque standard, car ils doivent pouvoir tourner chez l'enseignant. Vous pouvez relancer la commande autant de fois que nécessaire, car elle remplace le fichier.

Déposez ce fichier dans le dossier de dépôt du cloud de l'école :

<https://cloud.minesparis.psl.eu/index.php/s/jHW4F7fL6GdIEBA>

Le mot de passe du dossier est donné en cours. Vous ne voyez pas les fichiers déjà déposés, ni les vôtres ni ceux des autres. Si vous déposez une nouvelle version, seule la plus récente compte.

## Ce que contient le dépôt

```
README.md                  cet énoncé
RESULTATS.md               vos résultats, à remplir avant le rendu
tp2/modeles.py             vos modèles par comptage : le bigramme en exemple, les autres à écrire
tp2/neuronal.py            le défi : le trigramme neuronal à écrire, le chargement et l'entraînement
tp2/donnees.py             le chargement des mots et des trois jeux
tp2/score.py               la commande de score
tp2/rendu.py               la commande qui produit le fichier de rendu
donnees/civil_mots.txt     les 7 223 mots du Code civil
donnees/jeux.json          les mots de chacun des trois jeux
donnees/references.json    les pertes de validation de la correction, qui servent au contrôle
outils/                    les scripts qui ont servi à construire les jeux et qui servent à relever les rendus
```

## Source et licence des données

Les mots viennent du texte du Code civil, publié par Légifrance sous la Licence Ouverte 2.0 d'Etalab. La liste est celle du cours NLP de 2025–2026. Les trois jeux viennent du partage du cours n°3, tiré avec la graine 2026 : `outils/prepare.py` les refait.
