# Partie 2 du projet : défaut rare (inclusion). Les résultats sont écrits dans projet/resultats/defauts_rares.md
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch.nn as nn
from PIL import ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from ultralytics import YOLO

DOSSIER_PROJET = Path(__file__).resolve().parent
sys.path.insert(0, str(DOSSIER_PROJET.parent / "outils"))
import tp_utils as tp

import inspection
from inspection import tableau_md, COUT_FAUSSE_ALERTE, COUT_OUBLI

DOSSIER_RESULTATS = DOSSIER_PROJET / "resultats"
TYPE_RARE = "inclusion"
N_RARE = 15
# suréchantillonnage pour YOLO : 15 x 12 = 180 images, autant que les autres types
COPIES = 12
POIDS_YOLO = {
    "YOLO, toutes les images": inspection.CHEMIN_POIDS_YOLO,
    "YOLO, 15 inclusions": DOSSIER_PROJET / "poids" / "yolo_rare.pt",
    "YOLO, 15 inclusions recopiées 12 fois": DOSSIER_PROJET / "poids" / "yolo_rare_copies.pt",
}
SEUILS = [0.01, 0.02, 0.03, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6]


def jeu_reduit(x_methode, y_train, garder, avec_aug, k):
    x_tr = x_methode["train"][garder]
    y_tr = y_train[garder]
    if avec_aug:
        x_tr = np.vstack([x_tr, x_methode["aug"]])
        y_tr = np.concatenate([y_tr, np.full(len(x_methode["aug"]), k)])
    return x_tr, y_tr


def classifieur(methode, C, poids):
    if methode == "baseline":
        return make_pipeline(StandardScaler(), SVC(C=C, class_weight=poids))
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=C, class_weight=poids))


def ligne_classification(pred, y, noms, k):
    rare = y == k
    confusions = {}
    for p in pred[rare & (pred != k)]:
        confusions[noms[p]] = confusions.get(noms[p], 0) + 1
    return {"accuracy": round(float(np.mean(pred == y)), 3),
            f"{TYPE_RARE}s reconnues": f"{int(np.sum(pred[rare] == k))} / {int(rare.sum())}",
            f"autres types pris pour {TYPE_RARE}": int(np.sum(pred[~rare] == k)),
            f"{TYPE_RARE}s prises pour": ", ".join(f"{n} {c}" for n, c in confusions.items())}


def classification(texte):
    (images_train, y_train, images_val, y_val, images_test, y_test,
     noms) = tp.charger_neu(n_train_par_classe=180, n_val_par_classe=20, n_test_par_classe=100)
    y_train, y_val, y_test = np.array(y_train), np.array(y_val), np.array(y_test)
    k = noms.index(TYPE_RARE)

    # les 15 inclusions gardées sont tirées au hasard (graine fixe) parmi les 180 de l'entraînement
    gardees = np.random.default_rng(0).choice(np.flatnonzero(y_train == k), N_RARE, replace=False)
    garder = y_train != k
    garder[gardees] = True

    # augmentation : retournements horizontal, vertical et les deux, une inclusion retournée reste une inclusion
    dossier_aug = tp.SORTIES / "inclusions_augmentees"
    dossier_aug.mkdir(exist_ok=True)
    images_augmentees = []
    for i in gardees:
        img = tp.Image.open(images_train[i])
        for nom, version in [("h", ImageOps.mirror(img)), ("v", ImageOps.flip(img)),
                             ("hv", ImageOps.flip(ImageOps.mirror(img)))]:
            sortie = dossier_aug / f"{images_train[i].stem}_{nom}.png"
            version.save(sortie)
            images_augmentees.append(sortie)
    texte.append(f"## 1. Classification du type de défaut\n\nInclusions gardées dans l'entraînement : "
                 f"{', '.join(sorted(images_train[i].stem for i in gardees))}.\n\n"
                 f"Avec l'augmentation, chacune est ajoutée aussi retournée (horizontalement, verticalement, "
                 f"les deux), soit {N_RARE + len(images_augmentees)} images d'inclusion.\n")

    # mêmes descripteurs que les modèles retenus dans la partie 1 : HOG + LBP, et la dernière couche
    # d'EfficientNet-B0
    effnet = tp.charger_modele("efficientnet_b0")
    effnet.classifier = nn.Identity()
    transfo = tp.transformation(224)
    x = {"baseline": {}, "effnet": {}}
    for nom, images in [("train", images_train), ("aug", images_augmentees), ("val", images_val),
                        ("test", images_test)]:
        x["baseline"][nom] = np.stack([np.hstack([inspection.descripteur_hog(p), inspection.descripteur_lbp(p)])
                                       for p in images])
        x["effnet"][nom] = tp.extraire_embeddings(effnet, tp.DatasetImages(images, [0] * len(images), transfo))

    noms_methodes = {"baseline": "HOG + LBP + SVM (baseline)", "effnet": "EfficientNet-B0 + régression logistique"}
    # C retenus dans la partie 1 avec toutes les images (voir inspection.md)
    C_partie1 = {"baseline": 10, "effnet": 0.1}
    grilles_C = {"baseline": [0.1, 1, 10, 100], "effnet": [0.01, 0.1, 1, 10]}
    # solutions essayées : donner plus de poids aux inclusions dans la perte, ajouter les images retournées,
    # ou les deux
    solutions = {"aucune": (False, None), "poids équilibrés": (False, "balanced"),
                 "augmentation": (True, None), "augmentation + poids équilibrés": (True, "balanced")}

    sans_solution = {}
    retenu = {}
    for methode in ["baseline", "effnet"]:
        reglages = []
        for solution, (avec_aug, poids) in solutions.items():
            x_tr, y_tr = jeu_reduit(x[methode], y_train, garder, avec_aug, k)
            for C in grilles_C[methode]:
                pred = classifieur(methode, C, poids).fit(x_tr, y_tr).predict(x[methode]["val"])
                acc = float(np.mean(pred == y_val))
                reglages.append({"solution": solution, "C": C, "accuracy validation": round(acc, 3),
                                 f"{TYPE_RARE}s reconnues": int(np.sum(pred[y_val == k] == k))})
                # à égalité on garde le premier essayé : une solution n'est retenue que si elle fait mieux
                if methode not in retenu or acc > retenu[methode][0]:
                    retenu[methode] = (acc, solution, C)
                if solution == "aucune" and (methode not in sans_solution or acc > sans_solution[methode][0]):
                    sans_solution[methode] = (acc, solution, C)
        texte.append(f"### {noms_methodes[methode]} : réglage sur la validation\n\n"
                     f"Validation : {int(np.sum(y_val == k))} inclusions sur {len(y_val)} images.\n\n"
                     f"{tableau_md(reglages)}\nSans solution : C = {sans_solution[methode][2]}. "
                     f"Retenu : {retenu[methode][1]}, C = {retenu[methode][2]}.\n")

    # trois entraînements comparés : toutes les images (réglages de la partie 1), 15 inclusions sans solution,
    # 15 inclusions avec la solution retenue
    lignes = []
    for methode in ["baseline", "effnet"]:
        modele = classifieur(methode, C_partie1[methode], None).fit(x[methode]["train"], y_train)
        ligne = {"méthode": noms_methodes[methode], "entraînement": "toutes les images"}
        ligne.update(ligne_classification(modele.predict(x[methode]["test"]), y_test, noms, k))
        lignes.append(ligne)
        for titre, choix in [("15 inclusions", sans_solution[methode]), ("15 inclusions + solution", retenu[methode])]:
            solution = choix[1]
            C = choix[2]
            avec_aug, poids = solutions[solution]
            x_tr, y_tr = jeu_reduit(x[methode], y_train, garder, avec_aug, k)
            modele = classifieur(methode, C, poids).fit(x_tr, y_tr)
            ligne = {"méthode": noms_methodes[methode], "entraînement": f"{titre} ({solution})"}
            ligne.update(ligne_classification(modele.predict(x[methode]["test"]), y_test, noms, k))
            lignes.append(ligne)
    texte.append(f"### Test (mesuré une fois)\n\nTest : {int(np.sum(y_test == k))} inclusions sur "
                 f"{len(y_test)} images.\n\n{tableau_md(lignes)}\n")
    return [images_train[i].stem for i in gardees]


def creer_jeu_yolo(nom, gardees, copies):
    # même entraînement que la partie 1 sans les inclusions non gardées ; la validation et le test sont ceux
    # de la partie 1
    source = tp.DONNEES / "neu-yolo-projet"
    dossier = tp.DONNEES / nom
    config = dossier / "config.yaml"
    if config.exists():
        return config
    (dossier / "images" / "train").mkdir(parents=True)
    (dossier / "labels" / "train").mkdir(parents=True)
    for image in tp.lister_images(source, "train"):
        if image.stem.startswith(TYPE_RARE):
            if image.stem not in gardees:
                continue
            n = copies
        else:
            n = 1
        for c in range(n):
            nouveau_nom = image.stem if n == 1 else f"{image.stem}_copie{c}"
            shutil.copy(image, dossier / "images" / "train" / f"{nouveau_nom}{image.suffix}")
            shutil.copy(source / "labels" / "train" / f"{image.stem}.txt",
                        dossier / "labels" / "train" / f"{nouveau_nom}.txt")
    noms = "\n".join(f"  {i}: {n}" for i, n in enumerate(tp.NEU_CLASSES))
    config.write_text(f'path: "{dossier.as_posix()}"\ntrain: images/train\n'
                      f'val: "{(source / "images" / "val").as_posix()}"\n'
                      f'test: "{(source / "images" / "test").as_posix()}"\n'
                      f"names:\n{noms}\n")
    return config


def entrainer_yolo(config, chemin_poids):
    # mêmes réglages que dans la partie 1
    tp.fixer_graine(0)
    debut = time.perf_counter()
    modele = tp.charger_yolo("yolov8n.pt")
    modele.train(data=str(config), epochs=50, imgsz=320, batch=16, workers=0, plots=False, amp=False,
                 seed=0, project=str(tp.SORTIES / "yolo"), name=chemin_poids.stem, exist_ok=True, verbose=False)
    shutil.copy(tp.SORTIES / "yolo" / chemin_poids.stem / "weights" / "best.pt", chemin_poids)
    (chemin_poids.parent / f"{chemin_poids.stem}_duree.txt").write_text(f"{time.perf_counter() - debut:.0f}")


def filtrer(brutes, seuil):
    return [[(b, sc) for b, sc in zip(bx, scs) if sc >= seuil] for bx, scs, _ in brutes]


def inclusions_non_vues(images, predictions):
    annotees, non_vues = 0, 0
    for chemin, preds in zip(images, predictions):
        if chemin.stem.startswith(TYPE_RARE):
            verites = list(tp.lire_annotations(chemin)[0])
            annotees += len(verites)
            non_vues += inspection.evaluer_detections(preds, verites, 0.3)["fn"]
    return f"{non_vues} / {annotees}"


def ap_rare(yolo, config, partie):
    r = yolo.val(data=str(config), split=partie, imgsz=320, batch=16, workers=0, plots=False, verbose=False)
    k = tp.NEU_CLASSES.index(TYPE_RARE)
    return round(float(r.box.ap50[list(r.box.ap_class_index).index(k)]), 3)


def localisation(texte, entrainer, gardees):
    config = tp.DONNEES / "neu-yolo-projet" / "config.yaml"
    images_val = tp.lister_images(tp.DONNEES / "neu-yolo-projet", "val")
    images_test = tp.lister_images(tp.DONNEES / "neu-yolo-projet", "test")
    texte.append("## 2. Localisation des défauts\n\nMêmes critères que la partie 1 : IoU d'au moins 0,3 sans "
                 f"regarder le type, fausse alerte = {COUT_FAUSSE_ALERTE}, défaut non vu = {COUT_OUBLI}. La baseline "
                 "« écart au fond local » n'apprend rien, elle ne change donc pas quand on enlève des images.\n")

    jeux = {"YOLO, 15 inclusions": creer_jeu_yolo("neu-yolo-rare", gardees, 1),
            "YOLO, 15 inclusions recopiées 12 fois": creer_jeu_yolo("neu-yolo-rare-copies", gardees, COPIES)}
    for nom, config_rare in jeux.items():
        if entrainer or not POIDS_YOLO[nom].exists():
            entrainer_yolo(config_rare, POIDS_YOLO[nom])

    # pour chaque modèle, seuil de confiance choisi sur la validation (coût minimal), comme dans la partie 1
    reglages = []
    seuils = {}
    for nom, chemin in POIDS_YOLO.items():
        yolo = YOLO(str(chemin))
        brutes = tp.predictions_yolo(yolo, images_val, conf=0.01, taille=320, agnostique=True)
        meilleur = None
        for s in SEUILS:
            vp, fa, nv = inspection.compter(images_val, filtrer(brutes, s))
            cout = COUT_FAUSSE_ALERTE * fa + COUT_OUBLI * nv
            if meilleur is None or cout < meilleur[0]:
                meilleur = (cout, s, nv)
        cout, seuils[nom], nv = meilleur
        reglages.append({"modèle": nom, "AP@0.5 inclusion validation": ap_rare(yolo, config, "val"),
                         "seuil retenu": seuils[nom], "coût total validation": cout, "défauts non vus": nv,
                         "inclusions non vues": inclusions_non_vues(images_val, filtrer(brutes, seuils[nom]))})
    # le suréchantillonnage n'est gardé que s'il donne un coût plus bas sur la validation
    if reglages[2]["coût total validation"] < reglages[1]["coût total validation"]:
        decision = "le suréchantillonnage est gardé"
    else:
        decision = "le suréchantillonnage n'est pas gardé"
    texte.append(f"### Validation\n\n{tableau_md(reglages)}\nCoût sur la validation : {decision}.\n")

    preds_baseline = [inspection.detecter_classique(p, 25, 1.5, 800) for p in images_test]
    vp, fa, nv = inspection.compter(images_test, preds_baseline)
    lignes = [{"méthode": "baseline (écart au fond local, réglages de la partie 1)",
               "coût total test": COUT_FAUSSE_ALERTE * fa + COUT_OUBLI * nv, "défauts non vus": nv,
               "inclusions non vues": inclusions_non_vues(images_test, preds_baseline), "AP@0.5 inclusion test": "-"}]
    for nom, chemin in POIDS_YOLO.items():
        yolo = YOLO(str(chemin))
        preds = filtrer(tp.predictions_yolo(yolo, images_test, conf=0.01, taille=320, agnostique=True), seuils[nom])
        vp, fa, nv = inspection.compter(images_test, preds)
        lignes.append({"méthode": f"{nom}, seuil {seuils[nom]}",
                       "coût total test": COUT_FAUSSE_ALERTE * fa + COUT_OUBLI * nv, "défauts non vus": nv,
                       "inclusions non vues": inclusions_non_vues(images_test, preds),
                       "AP@0.5 inclusion test": ap_rare(yolo, config, "test")})
    texte.append(f"### Test (mesuré une fois)\n\n{tableau_md(lignes)}\n")


def lancer(entrainer=False):
    DOSSIER_RESULTATS.mkdir(exist_ok=True)
    tp.fixer_graine(0)
    texte = [f"# Partie 2 : défaut rare ({TYPE_RARE} réduit à {N_RARE} images d'entraînement)\n"]
    gardees = classification(texte)
    localisation(texte, entrainer, gardees)
    (DOSSIER_RESULTATS / "defauts_rares.md").write_text("\n".join(texte), encoding="utf-8")
    print("Résultats écrits dans", DOSSIER_RESULTATS / "defauts_rares.md")
