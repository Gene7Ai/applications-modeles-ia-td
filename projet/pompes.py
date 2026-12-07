"""
Partie 3 du projet : Maintenance des pomptes (séries temporelles) : SKAB

"""

import sys
import time
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
import math

DOSSIER_PROJET = Path(__file__).resolve().parent
sys.path.insert(0, str(DOSSIER_PROJET.parent / "outils"))
import tp_utils as tp


skab_dict =  tp.charger_skab()
print(len(skab_dict))
anomaly_free_df = skab_dict["anomaly-free"]
valve1_list = skab_dict["valve1"]
valve2_list = skab_dict["valve2"]
other_list =  skab_dict["other"]

CAPTEURS = [
    "Accelerometer1RMS", "Accelerometer2RMS", "Current",
    "Pressure", "Temperature", "Thermocouple", "Voltage", "Volume Flow RateRMS"
]


    

def creer_fenetres(df,labels = None , taille_fenetre=30, pas=5):
    #transforme une série de données
    fenetres = []
    l = []
    
    for i in range(0, len(df - taille_fenetre + 1, pas)):
        fenetres.append(df[i : i + taille_fenetre])
        if labels is not None:
            est_anormal = float(np.any(y[i:i + taille_fenetre] == 1))
            l.append(est_anormal)
        
    if labels is not None :
        return np.array(fenetres), np.array(l)
    return np.array(fenetres)


def separer_fichiers(donnees):
    #sépare les dataframes obtenus avec tp.charger_skab en une liste d'entraînement/validation et une liste de test
    
    train_val, test = [], []
    for groupe in ["valve1", "valve2", "other"]:
        nb_test = math.ceil(len(donnees[groupe]) * 0.2)
        dfs = donnees[groupe]
        train_val.extend(dfs[:-nb_test])
        test.extend(dfs[-nb_test:])
    return train_val, test






def couper_avant_anomalie(df, taille_fenetre):
    """2. Découpe un fichier en deux tableaux : (début sain, suite avec anomalies)."""
    X = df[CAPTEURS].values
    y = df["anomaly"].values
    
    # Indice de la 1ère anomalie (ou fin du fichier s'il n'y en a pas)
    idx_anom = int(np.argmax(y == 1)) if y.sum() > 0 else len(df)
    
    X_sain = X[:idx_anom]
    debut_val = max(0, idx_anom - taille_fenetre + 1)
    X_suite, y_suite = X[debut_val:], y[debut_val:]
    
    return X_sain, X_suite, y_suite    




#On sépare les fichiers entre ceux pour entraînement et validation et ceux pour test -> listes de dataframes
#Le but ici est d'empêcher les modèles de voir les données de test pendant l'entraînement
train_val_fichiers, test_fichiers = separer_fichiers(skab_dict)
train_val_fichiers.append(skab_dict["anomaly-free"])
print("----")
print(f"train_val_fichiers : {len(train_val_fichiers)}")
print(f"test_fichiers : {len(test_fichiers)}")

#On construit ensuite une li

x_sain, x_suite, y_suite = couper_avant_anomalie(skab_dict["valve1"][0], 30)
print((type(x_sain)))

series_train = [skab_dict["anomaly-free"][CAPTEURS].values]
print(type(series_train[0]))