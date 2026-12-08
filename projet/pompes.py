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

TAILLE_FENETRE = 48


    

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

def creer_fenetres2(valeurs, labels, taille_fenetres=30, pas=3):
    fenetres=[]
    l = []

    print("-----test creer fenetre 1------")
    print(valeurs)
    np.append(fenetres, valeurs[:5])
    print(fenetres)

    
    for i in range(0,len(valeurs) - taille_fenetres + 1, pas):
        fenetres.append(valeurs[i:i+taille_fenetres])
        if labels is not None:
            est_anormal = float(np.any(labels[i:i + taille_fenetres] == 1))
            l.append(est_anormal)
    if labels is not None:
        return np.array(fenetres), np.array(l)
    return np.array(fenetres)

def separer_fichiers(donnees):
    """sépare les dataframes obtenus avec tp.charger_skab en une liste entraînement/validation et une liste réservée
    exclusivement au test que les modèles ne verront pas pendant l'entraînement"""
    train_val, test = [], []
    for groupe in ["valve1", "valve2", "other"]:
        nb_test = math.ceil(len(donnees[groupe]) * 0.2)
        dfs = donnees[groupe]
        train_val.extend(dfs[:-nb_test])
        test.extend(dfs[-nb_test:])
    return train_val, test


def couper_avant_anomalie(df, taille_fenetre):
    """découpe un fichier (dataframe) en 2 tableaux : début sain (avant l'introduction d'anomalies) et sa suite, à partir de l'arrivée de l'anomalie
    ainsi que une liste y qui spécifie si X_suite[i] est une anomalie"""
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
#train_val_fichiers.append(skab_dict["anomaly-free"])
print("----")
print(f"train_val_fichiers : {len(train_val_fichiers)}")
print(f"test_fichiers : {len(test_fichiers)}")

def normaliser(valeurs):
    moyenne = valeurs.mean(axis=0)
    ecart_type = valeurs.std(axis=0)

    valeurs_normalisees = (valeurs - moyenne) / ecart_type

    return valeurs_normalisees    


def construire_dataset(donnees, taille_fenetre=30):

    train_normalise = []
    validation_normalise = []
    test_normalie = []

    #train_val_fichiers et test_fichiers sont des listes de dataframes
    train_val_fichiers, test_fichiers = separer_fichiers(donnees)

    #les trois series sont une serie de np.array, un array pour chaque fichier
    series_train = [donnees["anomaly-free"][CAPTEURS].values]
    series_val = []
    series_test = []
    print("-----")
    print(type(series_train))
    print(type(series_train[0]))


    for fichier in train_val_fichiers:
        x_sain, x_suite, y_suite = couper_avant_anomalie(fichier, taille_fenetre)
        if len(x_sain) > taille_fenetre:
            series_train.append(x_sain)
        if len(x_suite) > taille_fenetre:
            series_val.append((x_suite, y_suite))

    for fichier in test_fichiers:
        x = fichier[CAPTEURS].values
        y = fichier["anomaly"].values
        if len(x) > taille_fenetre:
            series_test.append((x, y))
    #à la fin de ces transformations, les membres de series_train[i] (avec i pour chaque fichier), sont des lignes contenant les valeurs pour chaque CAPTEUR
    #les membres de series_test[i] et series_val[i] sont des tuples (valeurs, étiquette = 1.0 ou 0.0)

    scalerTest = StandardScaler().fit(np.vstack(series_train[0][:5]))

    test_normalisation = normaliser(series_train[0][:5])
    test_normalisation_2 = scalerTest.transform(series_train[0][:5])

    for fichier in series_train:
        train_normalise.append(normaliser(fichier))


    print("----")
    print(train_normalise[0][:3])
    print(train_normalise[0].shape)

    print("------")
    test_fenetres = creer_fenetres2(train_normalise[0], labels=None, taille_fenetres=TAILLE_FENETRE)
    print(test_fenetres[0])
    print(f"len train_normalise[0] : {len(train_normalise[0])}")
    print(f"len_test_fenetres : {len(test_fenetres)}")
    print(f"len test_fenetres[0] : {len(test_fenetres[0])}")
    print(test_fenetres.shape)

    return test_fenetres


t = construire_dataset(skab_dict, TAILLE_FENETRE)
    


class AutoencodeurConv(nn.Module):
    def __init__(self, canaux):
        super().__init__()
        self.encodeur = nn.Sequential(
            nn.Conv1d(canaux, 16, 5, stride=2, padding=2), nn.ReLU(),   # longueur divisée par 2
            nn.Conv1d(16, 32, 5, stride=2, padding=2), nn.ReLU(),       # encore divisée par 2
            nn.Conv1d(32, 8, 3, padding=1))                             # le code : 8 canaux
        self.decodeur = nn.Sequential(
            nn.ConvTranspose1d(8, 32, 4, stride=2, padding=1), nn.ReLU(),   # longueur multipliée par 2
            nn.ConvTranspose1d(32, 16, 4, stride=2, padding=1), nn.ReLU(),
            nn.Conv1d(16, canaux, 3, padding=1))

    def forward(self, x):                   # x : (lot, temps, canaux)
        code = self.encodeur(x.transpose(1, 2))
        return self.decodeur(code).transpose(1, 2)

autoencodeur = AutoencodeurConv(t.shape[2])

autoencodeur, pertes = tp.entrainer_autoencodeur(autoencodeur, t, epoques=2)

print(pertes)



