# Partie 3 - Maintenance des pompes (séries temporelles) : SKAB

| Protocole | Entraînement (Train) | Validation (Val) | Test |
| --- | --- | --- | --- |
| Protocole 1 (Fichiers inconnus / Global) | 7731 fenêtres | 14369 fenêtres (70.6% anom.) | 4992 fenêtres (57.4% anom.) |
| Protocole 2 (Protocole B TP / Local 400s) | 4182 fenêtres | 17755 fenêtres (55.4% anom.) | 4992 fenêtres (57.4% anom.) |


### Coûts métiers des modèles

Le coût métier total est calculé comme suit :

- Coût par fausse alerte : 5

- Coût par anomalie manquée : 100

| Protocole | ACP (cout total) | Isolation Forest (cout total) | Autoencodeur (cout total) |
| --- | --- | --- | --- |
| Protocole 1 | 14155 | 10640 | 12130 |
| Protocole 2 | 10630 | 10630 | 35215 |



### Précision, rappel et AP des modèles

| Protocole | ACP Precision | ACP Rappel | ACP AP | IF Precision | IF Rappel | IF AP | AE Precision | AE Rappel | AE AP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Protocole 1 | 57.26% | 98.74% | 0.620 | 57.37% | 100.00% | 0.736 | 57.49% | 99.44% | 0.670 |
| Protocole 2 | 57.39% | 100.00% | 0.790 | 57.39% | 100.00% | 0.863 | 57.80% | 91.03% | 0.900 |

