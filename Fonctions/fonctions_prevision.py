"""Fonctions de prevision communes a tout le depot (une seule fois pour toutes).

Ce module regroupe, en version unique et bien documentee, les fonctions utiles
au mini-projet final (GHI Ajaccio) et reutilisables pour n'importe quelle
serie horaire :

- metriques normalisees du sujet (nMBE, nMAE, nRMSE, R2, NICE, SS), en % ;
- regles communes (0 la nuit h < 3 deg, jamais negatif) ;
- references : persistance et smart persistence ;
- construction des entrees/sorties X, y pour un modele a p retards ;
- modele AR(p) par moindres carres (ridge optionnel) ;
- ELM (Extreme Learning Machine) : apprentissage et prediction ;
- fenetre glissante (mise a jour en ligne de X'X et X'y) ;
- chargement des donnees GHI d'Ajaccio et du ciel clair Solis final.

Conventions d'index (identiques dans tous les scripts du depot) :
- les series ont N lignes ; decoupage chronologique strict du sujet final :
    apprentissage 1998-2005 : [0, 8*8760[   (I_TRAIN)
    validation    2006       : [8*8760, 9*8760[   (I_VALID)
    test          2007       : [9*8760, 10*8760[   (I_TEST, mesure une seule fois)
    2008                      : inutilise
- une "prevision pour l'heure cible t" est stockee a l'indice t ;
- construire_xy : la ligne i de X predit la cible t = i + p (ligne X de la
  cible t = indice t - p dans X).

Sources : fonctions_Alfred.py (metriques x100, prevision_ar, prevision_elm),
Fonctions_statistiques.py (metriques, afficher_statistiques), codes de Dylan,
Tom, Bahr, Malo pour les variantes AR/ELM/persistance testees a l'inter 2.
"""

from pathlib import Path

import numpy as np
import pandas as pd

# --- Chemins relatifs au depot ---
DOSSIER_PROJET = Path(__file__).resolve().parent.parent
FICHIER_GHI = DOSSIER_PROJET / "code" / "final" / "GLO_ajaccio.txt"
FICHIER_CIEL_CLAIR = DOSSIER_PROJET / "code" / "final" / "G_clearsky_h.csv"  # version finale (zone/w/aod optimaux)
DOSSIER_FIGURES = DOSSIER_PROJET / "Resultats" / "final" / "figures"
DOSSIER_TABLEAUX = DOSSIER_PROJET / "Resultats" / "final" / "tableaux"

N_AN = 8760                            # heures par an (pas de 29 fevrier)
I_TRAIN = slice(0, 8 * N_AN)           # 1998-2005
I_VALID = slice(8 * N_AN, 9 * N_AN)    # 2006
I_TEST = slice(9 * N_AN, 10 * N_AN)    # 2007


# ---------------------------------------------------------------------
# Donnees GHI Ajaccio
# ---------------------------------------------------------------------

def charger_donnees():
    """Charge le GHI mesure et le ciel clair Solis, ce dernier repete sur les 11 ans.

    Retourne (G_reel, G_cs, h_sol), trois vecteurs de longueur 96 360 :
    G_reel en Wh/m^2 (fichier en J/cm^2, d'ou / 0,36), G_cs en Wh/m^2,
    h_sol hauteur solaire en degres.
    """
    cs = pd.read_csv(FICHIER_CIEL_CLAIR, sep=";")
    g_cs_1an = cs["G_clearsky_h(W/m2)"].to_numpy()
    h_1an = cs["h_sol(deg)"].to_numpy()

    ghi = pd.read_csv(FICHIER_GHI, sep=";", header=None)
    g_reel = ghi.iloc[:, 2].to_numpy() / 0.36

    n = len(g_reel)
    repeter = lambda v: np.array([v[i % len(v)] for i in range(n)])
    return g_reel, repeter(g_cs_1an), repeter(h_1an)


# ---------------------------------------------------------------------
# Metriques (m = mesure, f = prevision, fp = persistance, fsp = smart persistence)
# Normalisees par la moyenne de la mesure, en % sauf R2, NICE et SS.
# ---------------------------------------------------------------------

def rmse(m, f):
    return float(np.sqrt(np.mean((np.asarray(f) - np.asarray(m)) ** 2)))


def nmbe(m, f):
    """Biais : > 0 si le modele surestime en moyenne. |nMBE| > 1 % -> se relire."""
    m, f = np.asarray(m), np.asarray(f)
    return 100 * np.mean(f - m) / np.mean(m)


def nmae(m, f):
    m, f = np.asarray(m), np.asarray(f)
    return 100 * np.mean(np.abs(f - m)) / np.mean(m)


def nrmse(m, f):
    m, f = np.asarray(m), np.asarray(f)
    return 100 * np.sqrt(np.mean((f - m) ** 2)) / np.mean(m)


def r2(m, f):
    m, f = np.asarray(m), np.asarray(f)
    return 1 - np.sum((f - m) ** 2) / np.sum((m - np.mean(m)) ** 2)


def nice(m, f, fp):
    """Moyenne pour k = 1, 2, 3 de Lk(modele) / Lk(persistance simple) ; < 1 = mieux que P."""
    m, f, fp = np.asarray(m), np.asarray(f), np.asarray(fp)
    out = 0.0
    for k in (1, 2, 3):
        out += (np.mean(np.abs(f - m) ** k) ** (1 / k)) / (np.mean(np.abs(fp - m) ** k) ** (1 / k))
    return out / 3


def ss(m, f, fsp):
    """Score de competence vs smart persistence : > 0 si meilleur que la SP."""
    return 1 - rmse(m, f) / rmse(m, fsp)


def bilan(m, f, fp, fsp):
    """Les 6 metriques du sujet sur un jeu d'heures donne."""
    return {
        "nMBE_%": nmbe(m, f),
        "nMAE_%": nmae(m, f),
        "nRMSE_%": nrmse(m, f),
        "R2": r2(m, f),
        "NICE": nice(m, f, fp),
        "SS": ss(m, f, fsp),
    }


def appliquer_regles(f, h_sol_cible):
    """Deux regles communes a tous les modeles : 0 si h < 3 deg a l'heure cible,
    et jamais de prevision negative."""
    return np.maximum(np.asarray(f, dtype=float), 0.0) * (np.asarray(h_sol_cible) >= 3)


# ---------------------------------------------------------------------
# Modeles de reference
# ---------------------------------------------------------------------

def persistance(mesures, h_sol):
    """P(t) = GHI(t-1), aligne sur les cibles [1:] (res[t-1] predit t), avec regles."""
    res = np.asarray(mesures)[:-1]
    res = np.where(res < 0, 0, res)
    res = np.where(np.asarray(h_sol)[1:] < 3, 0, res)
    return res


def smart_persistence(mesures, g_cs, h_sol):
    """SP(t) = GHI(t-1) - GHIcs(t-1) + GHIcs(t), aligne sur [1:], avec regles.
    C'est la reference a battre (score SS)."""
    m, g, h = np.asarray(mesures), np.asarray(g_cs), np.asarray(h_sol)
    res = m[:-1] - g[:-1] + g[1:]
    res = np.where(res < 0, 0, res)
    res = np.where(h[1:] < 3, 0, res)
    return res


# ---------------------------------------------------------------------
# Construction des entrees/sorties
# ---------------------------------------------------------------------

def construire_xy(serie, p):
    """Construit X et y pour un modele a p retards sur `serie` (longueur N).

    Ligne i (i de p-1 a N-2) : X[i] = [serie[i], ..., serie[i-p+1]] (plus recent
    en premier), y[i] = serie[i+1]. La ligne i predit donc la cible t = i+1 ;
    dans X, la ligne de la cible t est l'indice t - p.
    """
    serie = np.asarray(serie, dtype=float)
    n = len(serie)
    idx = np.arange(p - 1, n - 1)
    X = np.lib.stride_tricks.sliding_window_view(serie, p)[idx - (p - 1)]
    X = X[:, ::-1]
    y = serie[idx + 1]
    return X, y, idx + 1  # cibles t associees a chaque ligne


def matrice_calendrier(cibles):
    """Encodage sin/cos de l'heure et du jour de l'annee pour les cibles donnees
    (variables cycliques : 23 h est proche de 0 h)."""
    t = np.asarray(cibles)
    hr = t % 24
    jd = (t // 24) % 365
    return np.column_stack([
        np.sin(2 * np.pi * hr / 24), np.cos(2 * np.pi * hr / 24),
        np.sin(2 * np.pi * jd / 365), np.cos(2 * np.pi * jd / 365),
    ])


# ---------------------------------------------------------------------
# Modele AR(p)
# ---------------------------------------------------------------------

def prevision_ar(X, y, cibles, lignes_train, p, avg, g_cs, h_sol, lam=0.0):
    """AR(p) par moindres carres (MCO si lam=0, ridge sinon), appris sur `lignes_train`.

    Retourne pred[t] pour t dans `cibles` : yhat + avg + G_cs(t), avec les deux regles.
    """
    Xt = X[lignes_train]
    yt = y[lignes_train]
    if lam == 0:
        w = np.linalg.solve(Xt.T @ Xt, Xt.T @ yt)                    # MCO
    else:
        w = np.linalg.solve(Xt.T @ Xt + lam * np.eye(p), Xt.T @ yt)     # ridge
    f = X[np.asarray(cibles) - p] @ w + avg + np.asarray(g_cs)[cibles]
    return appliquer_regles(f, np.asarray(h_sol)[cibles])


def rolling_ar(X, y, cibles_range, p, avg, g_cs, h_sol, Wf, lam_r=1e-3):
    """AR(p) re-estime a chaque heure sur les Wf dernieres cibles connues.

    Mise a jour en ligne de A = X'X + lam_r*I et c = X'y : on ajoute la ligne
    de la cible qui vient d'etre observee et on retire la plus ancienne, sans
    recalculer toute la matrice. Retourne (pred, temps_ecoule_s).
    """
    import time
    t0 = time.perf_counter()
    N = len(h_sol)
    debut = cibles_range[0]
    rows0 = np.arange(debut - Wf - p, debut - p)   # fenetre initiale
    A = X[rows0].T @ X[rows0] + lam_r * np.eye(p)
    c = X[rows0].T @ y[rows0]
    pred = np.zeros(N)
    for t in cibles_range:
        wr = np.linalg.solve(A, c)
        pred[t] = X[t - p] @ wr + avg + g_cs[t]
        r_new, r_old = t - p, t - Wf - p
        A += np.outer(X[r_new], X[r_new]) - np.outer(X[r_old], X[r_old])
        c += X[r_new] * y[r_new] - X[r_old] * y[r_old]
    pred = appliquer_regles(pred, h_sol)
    return pred, time.perf_counter() - t0


# ---------------------------------------------------------------------
# ELM (Extreme Learning Machine, Huang et al. 2006)
# ---------------------------------------------------------------------

def elm_train(Xn, y, lignes_train, L, lam, seed):
    """ELM a L neurones caches : poids d'entree W_in et biais b tires au hasard
    (graine `seed`) puis figes ; seuls les poids de sortie beta sont appris,
    par pseudo-inverse de Moore-Penrose (lam=0) ou ridge (lam>0).
    """
    rng = np.random.default_rng(seed)
    W_in = rng.standard_normal((Xn.shape[1], L))
    b = rng.standard_normal(L)
    H = np.column_stack([np.ones(len(lignes_train)), np.tanh(Xn[lignes_train] @ W_in + b)])
    if lam == 0:
        beta = np.linalg.pinv(H) @ y[lignes_train]                              # ELM de base
    else:
        beta = np.linalg.solve(H.T @ H + lam * np.eye(L + 1), H.T @ y[lignes_train])  # ELM ridge
    return W_in, b, beta


def elm_pred(Xn, cibles, W_in, b, beta, p=None):
    """Sortie de l'ELM pour les cibles donnees.

    La ligne de X associee a la cible t est l'indice t - p (p = nombre de
    retards, PAS le nombre de colonnes de Xn : celui-ci peut etre plus grand
    si des entrees supplementaires, ex. sin/cos, ont ete ajoutees).
    """
    if p is None:
        p = Xn.shape[1]
    H = np.column_stack([np.ones(len(cibles)), np.tanh(Xn[np.asarray(cibles) - p] @ W_in + b)])
    return H @ beta
