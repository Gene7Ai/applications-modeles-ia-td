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

def couper_apres_temps(df, taille_fenetre):
    X = df[CAPTEURS].values
    y = df["anomaly"].values

    X_debut


def normaliser(valeurs, moyenne=None, ecart_type=None):
    if moyenne is None or ecart_type is None: 
        moyenne = valeurs.mean(axis=0)
        ecart_type = valeurs.std(axis=0)

    valeurs_normalisees = (valeurs - moyenne) / ecart_type

    return valeurs_normalisees, moyenne, ecart_type




def construire_dataset(donnees, taille_fenetre=48):

    train_normalise = []
    validation_normalise = []
    test_normalise = []

    #train_val_fichiers et test_fichiers sont des listes de dataframes
    train_val_fichiers, test_fichiers = separer_fichiers(donnees)

    #les trois series sont une serie de np.array, un array pour chaque fichier
    series_train = [donnees["anomaly-free"][CAPTEURS].values]
    series_val = []
    series_test = []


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


    #for fichier in series_train:
    #    train_normalise.append(normaliser(fichier))

    _, moyenne_train, ecart_type_train = normaliser(np.vstack(series_train))

    fenetres_train = []
    for serie in series_train :
        serie_normalisee, _,  _, = normaliser(serie, moyenne_train, ecart_type_train)
        fenetres_train.append(creer_fenetres2(serie_normalisee, labels=None,taille_fenetres=taille_fenetre))
    X_train = np.concatenate(fenetres_train, axis=0)

    fenetres_val_x, fenetres_val_y = [], []
    for x,y in series_val:
        serie_normalisee, _, _, = normaliser(x, moyenne_train, ecart_type_train)
        fx, fy = creer_fenetres2(serie_normalisee, labels= y, taille_fenetres=taille_fenetre)
        fenetres_val_x.append(fx)
        fenetres_val_y.append(fy)
    X_val = np.concatenate(fenetres_val_x, axis=0)
    Y_val = np.concatenate(fenetres_val_y, axis=0)


    fenetres_test_x, fenetres_test_y = [], []
    for x,y in series_test:
        serie_normalisee, _, _, normaliser(x, moyenne_train, ecart_type_train)
        fx, fy = creer_fenetres2(serie_normalisee, labels=y, taille_fenetres=taille_fenetre)
        fenetres_test_x.append(fx)
        fenetres_test_y.append(fy)
    X_test = np.concatenate(fenetres_test_x, axis=0)
    Y_test = np.concatenate(fenetres_test_y, axis=0)



    print("------")
    print(f"X_train.shape: {X_train.shape}")
    print(f"X_val.shape: {X_val.shape}")
    

    return X_train, (X_val, Y_val), (X_test, Y_test)


data_train, data_val, data_test = construire_dataset(skab_dict, TAILLE_FENETRE)

def entrainer_ACP(X_train):
    X_plat = X_train.reshape(len(X_train), -1)

    pca = PCA(n_components=0.9, random_state=42)
    pca.fit(X_plat)

    return pca

acp = entrainer_ACP(data_train)

def score_acp(acp_modele, X):
    '''Calcule la MSE de reconstruction pour chaque fenêtre du jeu de données fourni'''
    X_plat = X.reshape(len(X), -1)
    X_transforme = acp_modele.transform(X_plat)
    X_reconstruit = acp_modele.inverse_transform(X_transforme)

    return np.mean((X_plat - X_reconstruit) ** 2, axis=1)

scores_val = score_acp(acp, data_val[0])


print("----- precision / rappel -----")


def precision_rappel(scores, etiquettes, seuil):
    """Renvoie (precision, rappel) pour les alertes scores > seuil."""
    alertes = scores > seuil
    vrais_positifs = (alertes & (etiquettes == 1)).sum()
    
    nb_alertes = alertes.sum()
    nb_anomalies = (etiquettes == 1).sum()
    
    precision = float(vrais_positifs / nb_alertes) if nb_alertes > 0 else 0.0
    rappel = float(vrais_positifs / nb_anomalies) if nb_anomalies > 0 else 0.0
    
    return precision, rappel



def trouver_meilleur_seuil(scores, etiquettes, beta=2.0):
    """Utilise le score F_beta pour donner plus de poids aux oublis qu'aux fausses alertes"""
    min = np.min(scores)
    max = np.max(scores)

    seuils_candidats = np.linspace(min, max, 200)
    precisions  = []
    rappels = []
    f_beta_scores = []
    APs = []

    for seuil in seuils_candidats:
        p, r = precision_rappel(scores, etiquettes, seuil)
        denominateur = (beta**2 * p) + r
        f_beta = (1 + beta**2) * (p * r) / denominateur if denominateur > 0 else 0.0
        f_beta_scores.append(f_beta)

    meilleur_f1_arg = np.argmax(f_beta_scores)
    return seuils_candidats[meilleur_f1_arg], f_beta_scores[meilleur_f1_arg]


precision_val_acp, rappel_val_acp = precision_rappel(scores_val, data_val[1], 0.1)
print(f"[0.1] : precision_val : {precision_val_acp}, rappel_val : {rappel_val_acp}")
meileur_seuil, _ = trouver_meilleur_seuil(scores_val, data_val[1])
precision_val_acp, rappel_val_acp = precision_rappel(scores_val, data_val[1], meileur_seuil)
print(f"[{meileur_seuil}] : precision_val : {precision_val_acp}\n rappel_val : {rappel_val_acp}")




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

#autoencodeur = AutoencodeurConv(data_train.shape[2])

#autoencodeur, pertes = tp.entrainer_autoencodeur(autoencodeur, data_train, epoques=5)

#print(pertes)





