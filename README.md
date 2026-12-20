# Projet Usine 4.0 : inspection des tôles et maintenance des pompes

Module « Application au deep learning », ING3 option IA, CY Tech.

Membres du groupe : Xinyu YU et Nathan LE NESTOUR.

## Contenu du dépôt

```
README.md                ce fichier
projet/                  le projet : pipeline Python, poids des modèles, résultats et rapport.pdf
    pipeline.py          lance tout le projet
    inspection.py        partie 1 : type et position des défauts sur les tôles (NEU-DET)
    defauts_rares.py     partie 2 : défaut rare (inclusion réduit à 15 images d'entraînement)
    pompes.py            partie 3 : anomalies des pompes (SKAB)
    poids/               poids des modèles YOLO entraînés
    resultats/           résultats écrits par le pipeline
    rapport.pdf          le rapport
xinyu_yu/                TD de Xinyu (.py et .html dans __marimo__/)
nathan_le_nestour/       TD de Nathan
```

Le reste (`outils/`, `pyproject.toml`, `uv.lock`, etc.) vient du dépôt du cours.

## Installation

1. Installer uv (une fois par ordinateur), puis fermer et rouvrir le terminal :

   ```bash
   # Windows (PowerShell)
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   # macOS et Linux
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. Cloner le dépôt et créer l'environnement :

   ```bash
   git clone https://github.com/Gene7Ai/applications-modeles-ia-td
   cd applications-modeles-ia-td
   uv sync
   ```

3. Données :
   - NEU-DET n'est pas téléchargé automatiquement : chercher « NEU-DET » sur Kaggle, prendre une version avec
     les images et les annotations `.xml`, et décompresser le tout dans `donnees/NEU/` (comme pour le cours) ;
   - SKAB est téléchargé automatiquement au premier lancement (environ 4 Mo).

## Lancer le projet

```bash
uv run python projet/pipeline.py
```

Cette commande va des données jusqu'aux résultats sur le test, en utilisant les poids sauvegardés dans
`projet/poids/`. Durée mesurée : 2,6 minutes pour les trois parties (Intel Core i9, CPU seulement).

Pour refaire aussi les entraînements des trois YOLO et des deux autoencodeurs (environ 80 minutes sur CPU,
presque tout pour les YOLO) :

```bash
uv run python projet/pipeline.py --entrainer
```

## Résultats

- `projet/resultats/inspection.md` : partie 1 (réglages sur la validation, résultats sur le test, erreurs),
  avec les matrices de confusion `confusion_baseline.png` et `confusion_effnet.png` ;
- `projet/resultats/defauts_rares.md` : partie 2 ;
- `projet/resultats/pompes.md` : partie 3 ;
- `projet/rapport.pdf` : le rapport, avec l'analyse et nos recommandations.

## Usage des outils d'IA

Outils d'IA utilisés pour traduire, expliquer et améliorer la formulation de textes en français.
