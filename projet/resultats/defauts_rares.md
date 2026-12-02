# Partie 2 : défaut rare (inclusion réduit à 15 images d'entraînement)

## 1. Classification du type de défaut

Inclusions gardées dans l'entraînement : inclusion_100, inclusion_108, inclusion_117, inclusion_149, inclusion_168, inclusion_179, inclusion_233, inclusion_240, inclusion_241, inclusion_242, inclusion_270, inclusion_293, inclusion_47, inclusion_49, inclusion_54.

Avec l'augmentation, chacune est ajoutée aussi retournée (horizontalement, verticalement, les deux), soit 60 images d'inclusion.

### HOG + LBP + SVM (baseline) : réglage sur la validation

Validation : 20 inclusions sur 120 images.

| solution | C | accuracy validation | inclusions reconnues |
|---|---|---|---|
| aucune | 0.1 | 0.7 | 0 |
| aucune | 1 | 0.808 | 0 |
| aucune | 10 | 0.858 | 4 |
| aucune | 100 | 0.858 | 4 |
| poids équilibrés | 0.1 | 0.783 | 12 |
| poids équilibrés | 1 | 0.842 | 4 |
| poids équilibrés | 10 | 0.858 | 4 |
| poids équilibrés | 100 | 0.858 | 4 |
| augmentation | 0.1 | 0.7 | 0 |
| augmentation | 1 | 0.917 | 13 |
| augmentation | 10 | 0.942 | 14 |
| augmentation | 100 | 0.942 | 14 |
| augmentation + poids équilibrés | 0.1 | 0.8 | 16 |
| augmentation + poids équilibrés | 1 | 0.925 | 14 |
| augmentation + poids équilibrés | 10 | 0.942 | 14 |
| augmentation + poids équilibrés | 100 | 0.942 | 14 |

Sans solution : C = 10. Retenu : augmentation, C = 10.

### EfficientNet-B0 + régression logistique : réglage sur la validation

Validation : 20 inclusions sur 120 images.

| solution | C | accuracy validation | inclusions reconnues |
|---|---|---|---|
| aucune | 0.01 | 0.967 | 16 |
| aucune | 0.1 | 0.975 | 17 |
| aucune | 1 | 0.975 | 17 |
| aucune | 10 | 0.975 | 17 |
| poids équilibrés | 0.01 | 0.975 | 17 |
| poids équilibrés | 0.1 | 0.975 | 17 |
| poids équilibrés | 1 | 0.975 | 17 |
| poids équilibrés | 10 | 0.975 | 17 |
| augmentation | 0.01 | 0.975 | 17 |
| augmentation | 0.1 | 0.975 | 17 |
| augmentation | 1 | 0.975 | 17 |
| augmentation | 10 | 0.975 | 17 |
| augmentation + poids équilibrés | 0.01 | 0.975 | 17 |
| augmentation + poids équilibrés | 0.1 | 0.975 | 17 |
| augmentation + poids équilibrés | 1 | 0.975 | 17 |
| augmentation + poids équilibrés | 10 | 0.975 | 17 |

Sans solution : C = 0.1. Retenu : aucune, C = 0.1.

### Test (mesuré une fois)

Test : 100 inclusions sur 600 images.

| méthode | entraînement | accuracy | inclusions reconnues | autres types pris pour inclusion | inclusions prises pour |
|---|---|---|---|---|---|
| HOG + LBP + SVM (baseline) | toutes les images | 0.935 | 93 / 100 | 9 | pitted_surface 3, rolled-in_scale 1, scratches 3 |
| HOG + LBP + SVM (baseline) | 15 inclusions (aucune) | 0.838 | 29 / 100 | 0 | scratches 28, pitted_surface 39, patches 3, rolled-in_scale 1 |
| HOG + LBP + SVM (baseline) | 15 inclusions + solution (augmentation) | 0.918 | 80 / 100 | 6 | scratches 8, pitted_surface 11, rolled-in_scale 1 |
| EfficientNet-B0 + régression logistique | toutes les images | 0.997 | 98 / 100 | 0 | pitted_surface 1, scratches 1 |
| EfficientNet-B0 + régression logistique | 15 inclusions (aucune) | 0.985 | 91 / 100 | 0 | pitted_surface 3, scratches 4, patches 2 |
| EfficientNet-B0 + régression logistique | 15 inclusions + solution (aucune) | 0.985 | 91 / 100 | 0 | pitted_surface 3, scratches 4, patches 2 |


## 2. Localisation des défauts

Mêmes critères que la partie 1 : IoU d'au moins 0,3 sans regarder le type, fausse alerte = 1, défaut non vu = 20. La baseline « écart au fond local » n'apprend rien, elle ne change donc pas quand on enlève des images.

### Validation

| modèle | AP@0.5 inclusion validation | seuil retenu | coût total validation | défauts non vus | inclusions non vues |
|---|---|---|---|---|---|
| YOLO, toutes les images | 0.802 | 0.05 | 785 | 14 | 4 / 55 |
| YOLO, 15 inclusions | 0.629 | 0.1 | 864 | 27 | 10 / 55 |
| YOLO, 15 inclusions recopiées 12 fois | 0.686 | 0.05 | 796 | 17 | 8 / 55 |

Coût sur la validation : le suréchantillonnage est gardé.

### Test (mesuré une fois)

| méthode | coût total test | défauts non vus | inclusions non vues | AP@0.5 inclusion test |
|---|---|---|---|---|
| baseline (écart au fond local, réglages de la partie 1) | 19502 | 952 | 213 / 306 | - |
| YOLO, toutes les images, seuil 0.05 | 4155 | 71 | 14 / 306 | 0.802 |
| YOLO, 15 inclusions, seuil 0.1 | 4422 | 145 | 56 / 306 | 0.621 |
| YOLO, 15 inclusions recopiées 12 fois, seuil 0.05 | 4691 | 120 | 64 / 306 | 0.665 |

