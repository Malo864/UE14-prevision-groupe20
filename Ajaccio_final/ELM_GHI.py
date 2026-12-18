"""Etape 3 du sujet final : ELM de base sur le CSI normalise.

Modele : ELM a une couche cachee de L = 50 neurones, lambda = 0 (pseudo-inverse
de Moore-Penrose), initialisation n 1. Entrees = les p = 2 derniers CSI centres,
normalises par l'ecart-type de l'apprentissage (1998-2005).

Controle attendu (sujet) : nRMSE ~ 19,8 % sur le test 2007, heures de jour.
On mesure aussi la frugalite : nombre de parametres appris et temps de calcul,
compares a l'AR(2).
"""

import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sys
from pathlib import Path

# On reutilise les fonctions communes ecrites UNE SEULE FOIS dans Fonctions/
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Fonctions"))
from fonctions_prevision import (
    I_TRAIN, I_TEST, I_VALID, N_AN,
    charger_donnees, construire_xy, prevision_ar, elm_train, elm_pred,
    appliquer_regles, bilan, DOSSIER_FIGURES, DOSSIER_TABLEAUX,
)

P = 2          # ordre AR retenu a l'etape 2 (PACF + validation)
L = 50         # neurones caches de l'ELM de base
LAMBDA = 0.0   # ELM de base : pseudo-inverse
SEED = 1       # initialisation n 1

# --- Donnees ---
G_reel, G_cs, h_sol = charger_donnees()
N = len(G_reel)
CSI = G_reel - G_cs                                   # indice de ciel clair additif
avg_CSI = np.mean(CSI[I_TRAIN])                      # moyenne d'apprentissage SEULEMENT
CSI_c = CSI - avg_CSI                                # CSI centre
sd_CSI = np.std(CSI[I_TRAIN])                        # ecart-type d'apprentissage SEULEMENT

# Entrees normalisees (comme dans le sujet : Xn = X / sd)
X, y, cibles = construire_xy(CSI_c, P)
Xn = X / sd_CSI

lignes_train = np.where((cibles >= P) & (cibles <= 8 * N_AN - 1))[0]  # lignes dont la cible est en 1998-2005
cibles_valid = np.arange(8 * N_AN, 9 * N_AN)                              # cibles 2006 (validation)
cibles_test = np.arange(9 * N_AN, 10 * N_AN)                             # cibles 2007 (test)

# --- Apprentissage de l'ELM de base + temps de calcul ---
t0 = time.perf_counter()
W_in, b, beta = elm_train(Xn, y, lignes_train, L, LAMBDA, SEED)
t_train = time.perf_counter() - t0

# --- Prediction sur toutes les heures + temps de calcul ---
t0 = time.perf_counter()
yhat = elm_pred(Xn, np.arange(P, N), W_in, b, beta)   # yhat[k] predit la cible k+1
pred_ELM = np.zeros(N)
pred_ELM[P:] = yhat
pred_ELM = appliquer_regles(pred_ELM + avg_CSI + G_cs, h_sol)  # recoloration + 2 regles
t_pred = time.perf_counter() - t0

# --- AR(2) de reference, meme protocole, pour comparer temps et parametres ---
t0 = time.perf_counter()
pred_AR = np.zeros(N)
pred_AR[P:] = prevision_ar(X, y, np.arange(P, N), lignes_train, P, avg_CSI, G_cs, h_sol)
t_ar = time.perf_counter() - t0

# --- Persistance et smart persistence (references pour NICE et SS) ---
pred_P = appliquer_regles(np.concatenate([[0.0], G_reel[:-1]]), h_sol)
pred_SP = appliquer_regles(np.concatenate([[0.0], G_reel[:-1] - G_cs[:-1] + G_cs[1:]]), h_sol)

# --- Evaluation sur le test 2007 uniquement : jour puis toutes les heures ---
jour = h_sol[cibles_test] >= 3
lignes = []
for periode, masque in [("jour (h>=3)", jour), ("toutes_heures", np.ones(len(cibles_test), bool))]:
    te = cibles_test[masque]
    m = G_reel[te]
    for nom, f in [("ELM_base", pred_ELM), ("AR(2)", pred_AR)]:
        b = bilan(m, f[te], pred_P[te], pred_SP[te])
        b.update(modele=nom, periode=periode)
        lignes.append(b)
        print(f"[{periode}] {nom} : " + " | ".join(f"{k}={v:.3f}" for k, v in b.items() if k not in ("modele", "periode")))

# --- Tableau sauvegarde ---
tab = pd.DataFrame(lignes)[["periode", "modele", "nMBE_%", "nMAE_%", "nRMSE_%", "R2", "NICE", "SS"]]
fichier = DOSSIER_TABLEAUX / "Tableau_GHI_ELM_base_2007.csv"
tab.to_csv(fichier, sep=";", index=False)
print(f"\nTableau enregistre : {fichier}")

# --- Frugalite : parametres appris et temps ---
print("\n--- Frugalite ---")
print(f"AR(2)  : {P} parametres appris, apprentissage en {t_ar:.3f} s")
print(f"ELM L={L} : {L + 1} parametres appris (+ {2 * L} poids/biais aleatoires figes), "
      f"apprentissage en {t_train:.3f} s, prediction de {N} h en {t_pred:.3f} s")
nrmse_jour = 100 * np.sqrt(np.mean((pred_ELM[cibles_test[jour]] - G_reel[cibles_test[jour]]) ** 2)) / np.mean(G_reel[cibles_test[jour]])
print(f"Controle sujet (nRMSE test 2007, jour, ELM L=50 lambda=0 seed=1) : {nrmse_jour:.2f} % (sujet : ~19,8 %)")

# --- Figure : profil ELM vs AR vs mesure sur 3 jours d'ete 2007 ---
tranche = cibles_test[24 * 190: 24 * 190 + 72]
plt.figure(figsize=(11, 4))
plt.plot(tranche - 9 * N_AN, G_reel[tranche], "k-", label="GHI mesuré")
plt.plot(tranche - 9 * N_AN, pred_ELM[tranche], label=f"ELM base (L={L})")
plt.plot(tranche - 9 * N_AN, pred_AR[tranche], "--", label=f"AR({P})")
plt.xlabel("heure dans le test 2007")
plt.ylabel("GHI (Wh/m²)")
plt.title("Etape 3 : ELM de base vs AR(2) vs mesure, 3 jours d'été 2007")
plt.legend()
plt.tight_layout()
DOSSIER_FIGURES.mkdir(parents=True, exist_ok=True)
plt.savefig(DOSSIER_FIGURES / "ELM_base_vs_AR_2007.png", dpi=110)
plt.close()
print(f"Figure enregistree : {DOSSIER_FIGURES / 'ELM_base_vs_AR_2007.png'}")
