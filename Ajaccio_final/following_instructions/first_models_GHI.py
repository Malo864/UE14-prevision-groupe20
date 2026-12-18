#Prédiction avec persistance, ciel clair, smart persistance, et AR(p) et création de tableaux et figures associés.



import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # backend sans fenetre : le script tourne aussi en ligne de commande
import matplotlib.pyplot as plt
import datetime
import math
from pathlib import Path



# --- Chemins relatifs au depot (plus de chemins absolus en dur) ---
# Le script est dans code/final/ ; le ciel clair final (G_clearsky_h.csv,
# produit par solis_model.py avec zone/w/aod optimaux) et les
# mesures GHI sont dans le meme dossier code/final/.
DOSSIER_SCRIPT = Path(__file__).resolve().parent
DOSSIER_PROJET = DOSSIER_SCRIPT.parent.parent
FICHIER_CIEL_CLAIR = DOSSIER_SCRIPT / "G_clearsky_h.csv"
FICHIER_GHI = DOSSIER_SCRIPT / "GLO_ajaccio.txt"
DOSSIER_FIGURES = DOSSIER_PROJET / "Resultats" / "final" / "figures"
DOSSIER_TABLEAUX = DOSSIER_PROJET / "Resultats" / "final" / "tableaux"
DOSSIER_FIGURES.mkdir(parents=True, exist_ok=True)  # cree si absent

data=pd.read_csv(FICHIER_CIEL_CLAIR, sep=";")

G_cs = data["G_clearsky_h(W/m2)"].to_numpy()     #c'est le GHI clear sky avec les paramètres du cours de Cyril Voyant'
h_sol = data["h_sol(deg)"].to_numpy()


data=pd.read_csv(FICHIER_GHI, sep=";", header=None)

G_reel= data.iloc[:, 2].to_numpy()/0.36
G_cs=np.array([G_cs[i%len(G_cs)] for i in range(len(G_reel))])
h_sol=np.array([h_sol[i%len(h_sol)] for i in range(len(G_reel))])


h_sol_training=h_sol[:8*8760]
h_sol_valid=h_sol[8*8760:9*8760]
h_sol_test=h_sol[9*8760:]

G_reel_training=G_reel[:8*8760]
G_reel_valid=G_reel[8*8760:9*8760]
G_reel_test=G_reel[9*8760:]

G_cs_training=G_cs[:8*8760]
G_cs_valid=G_cs[8*8760:9*8760]
G_cs_test=G_cs[9*8760:]

CSI_training=G_reel[:8*8760]-G_cs[:8*8760]
CSI_validation=G_reel[8*8760:9*8760]-G_cs[8*8760:9*8760]
CSI_test=G_reel[9*8760:]-G_cs[9*8760:]
CSI=G_reel-G_cs


avg_CSI=np.mean(CSI)
print(avg_CSI)
#moyenne éloignée de 0, on centre pour prédire des variations et ne pas être influencé par une partie constante

avg_CSI_training=np.mean(CSI_training)
CSI_training_centered=CSI_training-avg_CSI_training
CSI_validation_centered=CSI_validation-avg_CSI_training
CSI_test_centered=CSI_test-avg_CSI_training
CSI_centered = CSI - avg_CSI_training


## tracé CSI
nb_heures=72
plt.figure()
plt.plot([i for i in range(nb_heures)], CSI_test[-100:-100+nb_heures])
plt.xlabel('heures')
plt.ylabel('CSI en Wh/m^2')
plt.tight_layout()
plt.savefig(DOSSIER_FIGURES / 'CSI_test_2007.png', dpi=110)  # figure sauvegardée au lieu de plt.show()
plt.close()
##PACF


from statsmodels.graphics.tsaplots import plot_pacf

fig, ax = plt.subplots(figsize=(12, 5))

plot_pacf(CSI_centered, lags=15, method='ywm', ax=ax)

plt.xlabel("Retard (lag)")
plt.ylabel("PACF")
plt.title("PACF du CSI centré")
plt.grid()
plt.tight_layout()
plt.savefig(DOSSIER_FIGURES / 'PACF_CSI.png', dpi=110)  # figure sauvegardée au lieu de plt.show()
plt.close()
#On penche vers p=2

##AR(p) : apprentissage et erreur




def prevision_ar(train, data_to_pred, G_cs_to_pred, p, avg, rules=True, h_sol_to_pred=None):
    # Chaque ligne contient p prix passés, du plus récent au plus ancien
    X = []
    y = []
    for t in range(p, len(train)):
        # Avec cette ligne on récupère les p valeurs qui précédent la position t
        X.append(train[t-p:t])
        y.append(train[t])

    X = np.array(X)
    y = np.array(y)

    # On apprend les coefficients avec la méthode des moindres carrés
    #W =np.linalg.lstsq(X, y, rcond=None)[0]
    Xt=np.transpose(X)
    bloc1=np.linalg.inv(np.dot(Xt,X))
    bloc2=np.dot(Xt,y)
    W=np.dot(bloc1,bloc2)

    previsions=[]
    # On parcourt uniquement les positions de validation :
    for t in range(p,len(data_to_pred)):
        X_test =data_to_pred[t-p:t]
        prediction =avg + np.dot(W, X_test) + G_cs_to_pred[t]

        if rules:
            prediction=max(0, prediction)
            # Règle de nuit : la prévision de l'heure cible t est nulle si le Soleil
            # est à moins de 3° à l'heure cible (h_sol_to_pred[t] = h(t), cible visée)
            if h_sol_to_pred[t]<3: prediction=0  # (bug corrige : 'predicition' n'existait pas, la règle ne s'appliquait jamais)

        previsions.append(prediction)
    return np.array(previsions)  #renvoie la valeur de GHI prédite sur les données de test, reconstruit avec la moyenne du CSi et le G_cs et avec les règles ou non



def nRMSE(trueValues,predictedValues):
    trueValues, predictedValues = np.array(trueValues), np.array(predictedValues)
    error = predictedValues - trueValues #on définit ici et = x̂t − xt
    return np.sqrt(np.mean(error**2))


tab_nRMSE=[]
tab_p=np.arange(1,12,1)
for p in tab_p:
    tab_nRMSE.append(nRMSE(G_reel_valid[p:], prevision_ar(CSI_training_centered,CSI_validation_centered, G_cs_valid, p, avg_CSI_training, rules=True, h_sol_to_pred=h_sol_valid) ))
plt.figure()
plt.plot(tab_p, tab_nRMSE)
plt.xlabel('ordre p du modèle AR')
plt.ylabel('RMSE (Wh/m^2) sur validation 2006')
plt.title('Choix de p : erreur sur la validation')
plt.tight_layout()
plt.savefig(DOSSIER_FIGURES / 'choix_p_AR_validation2006.png', dpi=110)  # figure sauvegardée au lieu de plt.show()
plt.close()

#À priori à nouveau, on prend p=2

##Tracé prédictions/mesures en 2007

p=2
pred=prevision_ar(CSI_training_centered, CSI_test_centered, G_cs_test, p, avg_CSI_training, rules=False, h_sol_to_pred=h_sol_test)

reel= G_reel_test[p:]

plt.figure()
plt.plot(pred[100:172], label='GHI prediction AR(2)')
plt.plot(reel[100:172], label='GHI réel')
plt.legend()
plt.xlabel('heures')
plt.ylabel('GHI en Wh/m^2')
plt.title('AR(2) vs mesure, 3 jours de 2007 (sans règles)')
plt.tight_layout()
plt.savefig(DOSSIER_FIGURES / 'AR2_vs_mesure_2007.png', dpi=110)  # figure sauvegardée au lieu de plt.show()
plt.close()


##Fonctions d'analyse et de prédiction

def persistance(mesures, h):
    res=mesures[:-1]  #prédit aux instants [1:] le GHI
    res=np.where(res<0,0,res)
    res=np.where(h[1:]<3,0,res)
    return res

def SP(mesures, G_clear_sky, h):
    res=mesures[:-1] - G_clear_sky[:-1] + G_clear_sky[1:]  #prédit aux instants [1:]
    res=np.where(res<0,0,res)
    res=np.where(h[1:]<3,0,res)
    return res

def nmbe(mesures, previsions):
    mesures = np.asarray(mesures)
    previsions = np.asarray(previsions)
    erreurs = previsions - mesures
    return 100 * np.mean(erreurs) / np.mean(mesures)


def nmae(mesures, previsions):
    mesures = np.asarray(mesures)
    previsions = np.asarray(previsions)
    erreurs = previsions - mesures
    return 100 * np.mean(np.abs(erreurs)) / np.mean(mesures)


def nrmse(mesures, previsions):
    mesures = np.asarray(mesures)
    previsions = np.asarray(previsions)
    erreurs = previsions - mesures
    return 100 * np.sqrt(np.mean(erreurs ** 2)) / np.mean(mesures)


def r2(mesures, previsions):
    mesures = np.asarray(mesures)
    previsions = np.asarray(previsions)
    erreurs = previsions - mesures
    return 1 - np.sum(erreurs ** 2) / np.sum(
        (mesures - np.mean(mesures)) ** 2)


def nice_sigma(mesures, previsions, previsions_persistance):
    mesures = np.asarray(mesures)
    previsions = np.asarray(previsions)
    previsions_persistance = np.asarray(previsions_persistance)

    erreurs =previsions- mesures
    erreurs_persistance= previsions_persistance - mesures

    rapports= []

    for k in [1, 2, 3]:
        erreur_modele =np.mean(np.abs(erreurs) ** k) ** (1 / k)
        erreur_reference =np.mean(np.abs(erreurs_persistance) ** k)** (1 / k)

        rapports.append(erreur_modele / erreur_reference)

    return np.mean(rapports)

def bilan_erreurs(mesures, previsions, previsions_persistance):
    return {
        "nMBE (%)": nmbe(mesures, previsions),
        "nMAE (%)": nmae(mesures, previsions),
        "nRMSE (%)": nrmse(mesures, previsions),
        "R2": r2(mesures, previsions),
        "NICE_sigma": nice_sigma(
            mesures, previsions, previsions_persistance)}


##
# =====================================================================
# ÉVALUATION PROPRE DU SOCLE (étape 2 du sujet final)
# - uniquement sur le test 2007 (jamais sur train/validation)
# - d'abord heures de jour (h >= 3° à l'heure cible), puis toutes les heures
# - 4 modèles : persistance P, ciel clair CS, smart persistence SP, AR(p)
# - 6 métriques : nMBE, nMAE, nRMSE, R2, NICE (vs persistance), SS (vs SP)
# =====================================================================

# --- Construction des prédictions sur TOUTE la série, puis on sélectionne 2007 ---
# Convention d'index : une prédiction "pour l'heure t" est stockée à l'indice t.
N = len(G_reel)
TE_DEBUT, TE_FIN = 9*8760, 10*8760          # indices 0-based du test 2007
te = np.arange(TE_DEBUT, TE_FIN)              # heures cibles du test 2007
jour = h_sol[te] >= 3                         # masque "heures de jour" (h >= 3° à l'heure cible)

# Persistance P(t) = GHI(t-1), CS(t) = GHIcs(t), SP(t) = GHI(t-1) - GHIcs(t-1) + GHIcs(t)
# persistance() et SP() renvoient des tableaux alignés sur les cibles [1:], d'où le décalage -1
G_persistance = persistance(G_reel, h_sol)     # G_persistance[t-1] = prédiction pour t
G_SP = SP(G_reel, G_cs, h_sol)                 # idem
G_CS = np.where(h_sol < 3, 0.0, G_cs)          # ciel clair seul, règle de nuit appliquée

p = 2                                         # ordre retenu (PACF + validation, cf. figures)
G_ar = prevision_ar(CSI_training_centered, CSI_centered, G_cs, p, avg_CSI_training,
                    rules=True, h_sol_to_pred=h_sol)  # G_ar[t-p] = prédiction pour t

# Tableau plein (indice = heure cible), pour un tracé et une sélection faciles
pred = {
    "P":  np.concatenate([[0.0], G_persistance]),
    "CS": G_CS,
    "SP": np.concatenate([[0.0], G_SP]),
    "AR": np.concatenate([np.zeros(p), G_ar]),
}
mes = G_reel  # mesure associée à chaque heure cible


def ss(mesures, previsions, previsions_sp):
    # SS = 1 - RMSE(modele) / RMSE(smart persistence) ; > 0 si meilleur que la SP
    rmse_modele = np.sqrt(np.mean((previsions - mesures) ** 2))
    rmse_sp = np.sqrt(np.mean((previsions_sp - mesures) ** 2))
    return 1 - rmse_modele / rmse_sp


def bilan_complet(mesures, previsions, previsions_persistance, previsions_sp):
    # Ajoute SS au bilan existant (NICE se compare à la persistance simple)
    b = bilan_erreurs(mesures, previsions, previsions_persistance)
    b["SS"] = ss(mesures, previsions, previsions_sp)
    return b


# --- Évaluation : test 2007, heures de jour puis toutes les heures ---
lignes_tableau = []
for periode, masque in [("jour (h>=3)", jour), ("toutes_heures", np.ones(len(te), dtype=bool))]:
    m = mes[te[masque]]
    fp = pred["P"][te[masque]]
    fsp = pred["SP"][te[masque]]
    for nom in ["P", "CS", "SP", "AR"]:
        b = bilan_complet(m, pred[nom][te[masque]], fp, fsp)
        b["modele"] = nom
        b["periode"] = periode
        lignes_tableau.append(b)
        print(f"[{periode}] {nom} : " + " | ".join(f"{k}={v:.3f}" for k, v in b.items() if k not in ("modele", "periode")))

# --- Tableau sauvegardé (séparateur ';' comme les autres tableaux du dépôt) ---
import pandas as _pd
tableau = _pd.DataFrame(lignes_tableau)[["periode", "modele", "nMBE (%)", "nMAE (%)", "nRMSE (%)", "R2", "NICE_sigma", "SS"]]
tableau.columns = ["periode", "modele", "nMBE_%", "nMAE_%", "nRMSE_%", "R2", "NICE", "SS"]
fichier_tableau = DOSSIER_TABLEAUX / "Tableau_GHI_socle_2007.csv"
tableau.to_csv(fichier_tableau, sep=";", index=False)
print(f"\nTableau du socle enregistré : {fichier_tableau}")

# --- Profils prévisions / mesures sur quelques jours de 2007 (test) ---
# 3 jours d'été (juillet) et 3 jours d'hiver (janvier) de l'année de test
for nom_periode, debut_heure in [("ete", 24 * 190), ("hiver", 24 * 10)]:
    tranche = te[debut_heure:debut_heure + 72]  # 72 h = 3 jours dans le test 2007
    plt.figure(figsize=(11, 4))
    plt.plot(tranche - TE_DEBUT, mes[tranche], "k-", label="GHI mesuré")
    for nom in ["P", "SP", "AR"]:
        plt.plot(tranche - TE_DEBUT, pred[nom][tranche], label=nom)
    plt.xlabel("heure dans le test 2007")
    plt.ylabel("GHI (Wh/m²)")
    plt.title(f"Profils prévisions vs mesures, 3 jours de {nom_periode} 2007")
    plt.legend()
    plt.tight_layout()
    plt.savefig(DOSSIER_FIGURES / f"profils_2007_{nom_periode}.png", dpi=110)
    plt.close()
print(f"Figures de profils enregistrées dans {DOSSIER_FIGURES}")




















