"""Le programme que `releve.py` lance dans le bac à sable, une fois par rendu.

Il mesure les modèles d'un élève (tp2/modeles.py) avec tp2/score.py, sur le jeu de validation et, avec
les réglages de CHOIX, sur le jeu de test. Il écrit les résultats en JSON sur une ligne qui commence
par la marque reçue en argument. Le bac à sable ne contient pas les pertes de référence : la
comparaison se fait hors du bac à sable, avec le code de l'enseignant.

    python3 bac.py MARQUE
"""

import json
import math
import sys

MARQUE = sys.argv[1]


def en_json(v):
    """Une valeur que json sait écrire. L'infini devient « inf », le reste inconnu sa représentation."""
    if v is None or isinstance(v, (bool, int, str)):
        return v
    if isinstance(v, float):
        return "inf" if math.isinf(v) else (repr(v) if math.isnan(v) else v)
    if isinstance(v, dict):
        return {str(k): en_json(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, set, frozenset)):
        return [en_json(x) for x in v]
    return repr(v)


def main():
    try:
        from tp2 import donnees, score
        import tp2.modeles as modeles
    except BaseException as e:  # même une sortie du programme pendant l'import doit être rapportée
        print(MARQUE + json.dumps({"erreur": f"import de tp2/modeles.py : {type(e).__name__} : {e}"}))
        return
    app, val = donnees.mots("apprentissage"), donnees.mots("validation")
    sortie = {"validation": score.mesure_tout(modeles, app, val), "test": score.mesure_test(modeles),
              "choix": getattr(modeles, "CHOIX", None)}
    print(MARQUE + json.dumps(en_json(sortie)))


if __name__ == "__main__":
    main()
