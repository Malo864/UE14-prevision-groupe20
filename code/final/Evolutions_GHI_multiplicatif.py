# L'objectif de ce code est de tester une modélisation multiplicative par opposition à une modélisation additive que l'on n'avait jusqu'ici jamais adoptée

import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# On reutilise les fonctions communes ecrites UNE SEULE FOIS dans Fonctions/
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Fonctions"))
from fonctions_prevision import (
    I_TRAIN, N_AN,
    charger_donnees, construire_xy, elm_train, elm_pred,
    appliquer_regles, bilan, DOSSIER_FIGURES, DOSSIER_TABLEAUX,
)

P = 2  # ordre AR retenu a l'etape 2

# ============================ Donnees communes ============================
G_reel, G_cs, h_sol = charger_donnees()
N = len(G_reel)
CSI = G_reel - G_cs
avg_CSI = np.mean(CSI[I_TRAIN])
CSI_c = CSI - avg_CSI
sd_CSI = np.std(CSI[I_TRAIN])

X, y, _ = construire_xy(CSI_c, P)      # X[i] : p retards, predit la cible t = i+1
Xn = X / sd_CSI                          # entrees normalisees

cibles_train = np.arange(P, 8 * N_AN)    # cibles dont l'apprentissage est en 1998-2005
lignes_train = cibles_train - P          # lignes de X associees
cibles_valid = np.arange(8 * N_AN, 9 * N_AN)
cibles_test = np.arange(9 * N_AN, 10 * N_AN)
jour_valid = h_sol[cibles_valid] >= 3
jour_test = h_sol[cibles_test] >= 3

# References pour NICE (persistance) et SS (smart persistence), sur tout le domaine
pred_P = appliquer_regles(np.concatenate([[0.0], G_reel[:-1]]), h_sol)
pred_SP = appliquer_regles(np.concatenate([[0.0], G_reel[:-1] - G_cs[:-1] + G_cs[1:]]), h_sol)

DOSSIER_FIGURES.mkdir(parents=True, exist_ok=True)
resultats = []  # lignes du tableau des evolutions


def enregistrer(evolution, modele, pred, nrmse_val, param, t_train, retenue):
    """Mesure le modele UNE SEULE FOIS sur le test 2007 (heures de jour) et
    ajoute la ligne au tableau des evolutions."""
    te = cibles_test[jour_test]
    m = G_reel[te]
    b = bilan(m, pred[te], pred_P[te], pred_SP[te])
    ligne = {
        "evolution": evolution, "modele": modele,
        "nRMSE_val_%": nrmse_val, "nRMSE_test_%": b["nRMSE_%"],
        "NICE_test": b["NICE"], "nMBE_test_%": b["nMBE_%"],
        "param": param, "temps_apprentissage_s": round(t_train, 3),
        "retenue": retenue,
    }
    resultats.append(ligne)
    print(f"{evolution} | {modele} : nRMSE val {nrmse_val:.2f} % -> test {b['nRMSE_%']:.2f} % "
          f"(NICE {b['NICE']:.3f}, nMBE {b['nMBE_%']:.2f} %)", flush=True)


def pred_elm_full(Xin, L, lam, seed, avg, g_cs_ref):
    """Entraine un ELM sur l'apprentissage et renvoie le GHI prevu (avec regles)
    pour toutes les cibles [P, N-1]."""
    t0 = time.perf_counter()
    W_in, b, beta = elm_train(Xin, y, lignes_train, L, lam, seed)
    t_train = time.perf_counter() - t0
    cibles = np.arange(P, N)
    yhat = elm_pred(Xin, cibles, W_in, b, beta)
    pred = np.zeros(N)
    pred[P:] = appliquer_regles(yhat + avg + g_cs_ref[cibles], h_sol[cibles])
    return pred, t_train


def nrmse_val_elm(Xin, L, lam, seed, avg, g_cs_ref):
    """nRMSE (jour) sur la validation 2006 d'un ELM (reglage des hyperparametres)."""
    W_in, b, beta = elm_train(Xin, y, lignes_train, L, lam, seed)
    yhat = elm_pred(Xin, cibles_valid, W_in, b, beta)
    f = appliquer_regles(yhat + avg + g_cs_ref[cibles_valid], h_sol[cibles_valid])
    m = G_reel[cibles_valid[jour_valid]]
    return 100 * np.sqrt(np.mean((f[jour_valid] - m) ** 2)) / np.mean(m)


# ============================ 6.1 ELM optimise ============================
print("=== 6.1 Optimisation de l'ELM (grille L x lambda, 3 graines/case) ===", flush=True)
Ls = [5, 10, 20, 50, 100, 200, 500]
lambdas = 10.0 ** np.arange(-6, 3)  # 1e-6 .. 1e2
# Lignes de X pour la validation (cible t -> ligne t-P)
rows_valid = cibles_valid - P
Xv = Xn[rows_valid]
m_val = G_reel[cibles_valid[jour_valid]]
E = np.zeros((len(Ls), len(lambdas)))
for iL, L in enumerate(Ls):
    for s in (1, 2, 3):
        # H ne depend que de (L, seed) : on le calcule UNE FOIS, puis on reutilise
        # HTH et H'y pour tous les lambda (le ridge ne change que la diagonale)
        rng = np.random.default_rng(s)
        W_in = rng.standard_normal((Xn.shape[1], L))
        b = rng.standard_normal(L)
        H_tr = np.column_stack([np.ones(len(lignes_train)), np.tanh(Xn[lignes_train] @ W_in + b)])
        HTH = H_tr.T @ H_tr
        HTy = H_tr.T @ y[lignes_train]
        H_va = np.column_stack([np.ones(len(rows_valid)), np.tanh(Xv @ W_in + b)])
        for il, lam in enumerate(lambdas):
            beta = np.linalg.solve(HTH + lam * np.eye(L + 1), HTy)
            f = appliquer_regles(H_va @ beta + avg_CSI + G_cs[cibles_valid], h_sol[cibles_valid])
            E[iL, il] += 100 * np.sqrt(np.mean((f[jour_valid] - m_val) ** 2)) / np.mean(m_val) / 3
    print(f"L={L:4d} : meilleur lambda={lambdas[np.argmin(E[iL])]:.0e}, nRMSE val {E[iL].min():.2f} %", flush=True)

Emin = E.min(axis=1)
iL = int(np.where(Emin <= 1.005 * Emin.min())[0][0])  # parcimonie : plus petit L a 0,5 % du meilleur
il = int(np.argmin(E[iL]))
L_opt, lam_opt = Ls[iL], lambdas[il]
print(f"Grille -> L = {L_opt}, lambda = {lam_opt:.0e} (nRMSE val {E[iL, il]:.2f} %)", flush=True)

# Recherche de candidats : 50 initialisations a (L, lambda) fixes, choix sur validation
Nc = 50
err = np.array([nrmse_val_elm(Xn, L_opt, lam_opt, s, avg_CSI, G_cs) for s in range(1, Nc + 1)])
s_best = int(np.argmin(err)) + 1
print(f"50 candidats : moy {err.mean():.2f} % | ecart-type {err.std():.2f} | min {err.min():.2f} % (seed {s_best}) | max {err.max():.2f} %", flush=True)

pred_ELM_opt, t_train = pred_elm_full(Xn, L_opt, lam_opt, s_best, avg_CSI, G_cs)
enregistrer("6.1 ELM optimise", f"ELM L={L_opt} lambda={lam_opt:.0e} seed={s_best}", pred_ELM_opt,
             err.min(), f"{L_opt + 1} param appris", t_train, "oui")

plt.figure(figsize=(7, 4))
plt.plot(Ls, Emin, "o-")
plt.xlabel("nombre de neurones L")
plt.ylabel("nRMSE validation 2006 (%)")
plt.title("6.1 : meilleur lambda pour chaque L (validation 2006)")
plt.tight_layout()
plt.savefig(DOSSIER_FIGURES / "ELM_grille_L.png", dpi=110)
plt.close()

plt.figure(figsize=(7, 4))
plt.plot(np.arange(1, Nc + 1), err, "o")
plt.xlabel("initialisation s")
plt.ylabel("nRMSE validation 2006 (%)")
plt.title(f"6.1 : dispersion des {Nc} initialisations (L={L_opt}, lambda={lam_opt:.0e})")
plt.tight_layout()
plt.savefig(DOSSIER_FIGURES / "ELM_50_initialisations.png", dpi=110)
plt.close()

# ============================ 6.2 Schema multiplicatif ============================
print("=== 6.2 Schema multiplicatif (indice kc) ===", flush=True)

# kc = GHI / G_cs lorsque le ciel clair est suffisamment eleve.
# En dehors de ces heures, kc = 1 (valeur neutre) pour eviter les divisions instables.
kc = np.ones(N)
ok_kc = G_cs > 50
kc[ok_kc] = G_reel[ok_kc] / G_cs[ok_kc]

# Meme centrage/normalisation que pour le CSI additif : statistiques sur 1998-2005.
avg_kc = np.mean(kc[I_TRAIN])
kc_c = kc - avg_kc
sd_kc = np.std(kc[I_TRAIN])

Xk, yk, _ = construire_xy(kc_c, P)
Xkn = Xk / sd_kc

# Meme ELM optimise en 6.1 : aucun nouvel hyperparametre n'est ajuste.
t0 = time.perf_counter()
W_in_kc, b_kc, beta_kc = elm_train(
    Xkn, yk, lignes_train, L_opt, lam_opt, s_best
)
t_kc = time.perf_counter() - t0

# Prediction de kc, puis retour au GHI par multiplication par le ciel clair.
cibles = np.arange(P, N)
yhat_kc = elm_pred(Xkn, cibles, W_in_kc, b_kc, beta_kc)
pred_kc = np.zeros(N)
pred_kc[P:] = appliquer_regles(
    (yhat_kc + avg_kc) * G_cs[cibles], h_sol[cibles]
)

# Reglage/evaluation intermediaire sur la validation 2006 uniquement.
yhat_kc_valid = elm_pred(Xkn, cibles_valid, W_in_kc, b_kc, beta_kc)
f_kc_valid = appliquer_regles(
    (yhat_kc_valid + avg_kc) * G_cs[cibles_valid],
    h_sol[cibles_valid]
)
m_kc_valid = G_reel[cibles_valid[jour_valid]]
nrmse_kc_val = (
    100 * np.sqrt(np.mean(
        (f_kc_valid[jour_valid] - m_kc_valid) ** 2
    )) / np.mean(m_kc_valid)
)

enregistrer(
    "6.2 Schema multiplicatif",
    f"ELM kc L={L_opt} lambda={lam_opt:.0e} seed={s_best}",
    pred_kc, nrmse_kc_val, f"{L_opt + 1} param appris", t_kc, "a discuter"
)

# ============================ 6.3 Differenciation ============================
print("=== 6.3 Differenciation ===", flush=True)
d = np.concatenate([[0.0], np.diff(CSI_c)])       # d(t) = CSI_c(t) - CSI_c(t-1)
Xd, yd, _ = construire_xy(d, P)
Xdn = Xd / np.std(d[I_TRAIN])


def pred_diff_elm(L, lam, seed):
    """ELM sur la serie differenciee, puis integration : CSI(t) = CSI(t-1) + dhat(t)."""
    t0 = time.perf_counter()
    W_in, b, beta = elm_train(Xdn, yd, lignes_train, L, lam, seed)
    t_train = time.perf_counter() - t0
    cibles = np.arange(P, N)
    dhat = elm_pred(Xdn, cibles, W_in, b, beta)
    csi_pred = np.zeros(N)
    csi_pred[P:] = CSI_c[P - 1: N - 1] + dhat    # CSI_c(t-1) connu a t : causalite respectee
    pred = appliquer_regles(csi_pred + avg_CSI + G_cs, h_sol)
    # nRMSE validation (jour) pour le reglage
    dhat_v = elm_pred(Xdn, cibles_valid, W_in, b, beta)
    csi_v = CSI_c[cibles_valid - 1] + dhat_v
    f_v = appliquer_regles(csi_v + avg_CSI + G_cs[cibles_valid], h_sol[cibles_valid])
    m_v = G_reel[cibles_valid[jour_valid]]
    nrmse_v = 100 * np.sqrt(np.mean((f_v[jour_valid] - m_v) ** 2)) / np.mean(m_v)
    return pred, nrmse_v, t_train


pred_diff, nrmse_diff_val, t_diff = pred_diff_elm(L_opt, lam_opt, s_best)
enregistrer("6.3 Differenciation", f"ELM diff L={L_opt}", pred_diff, nrmse_diff_val,
             f"{L_opt + 1} param appris", t_diff, "a discuter")

# ============================ 6.4 Variables calendaires sin/cos ============================
print("=== 6.4 Sin/cos (heure, jour de l'annee) ===", flush=True)
t = np.arange(P, N)                            # ligne i de X -> heure cible t = i + P
hr = t % 24
jd = (t // 24) % 365
CAL = np.column_stack([np.sin(2 * np.pi * hr / 24), np.cos(2 * np.pi * hr / 24),
                       np.sin(2 * np.pi * jd / 365), np.cos(2 * np.pi * jd / 365)])
Xc = np.column_stack([Xn, CAL])                    # entrees augmentees
t0 = time.perf_counter()
W_in, b, beta = elm_train(Xc, y, lignes_train, L_opt, lam_opt, s_best)
t_cal = time.perf_counter() - t0
yhat = elm_pred(Xc, np.arange(P, N), W_in, b, beta, p=P)  # p explicite : Xc a p+4 colonnes
pred_cal = np.zeros(N)
pred_cal[P:] = appliquer_regles(yhat + avg_CSI + G_cs[P:], h_sol[P:])
# nRMSE validation (jour)
yhat_v = elm_pred(Xc, cibles_valid, W_in, b, beta, p=P)
f_v = appliquer_regles(yhat_v + avg_CSI + G_cs[cibles_valid], h_sol[cibles_valid])
m_v = G_reel[cibles_valid[jour_valid]]
nrmse_cal_val = 100 * np.sqrt(np.mean((f_v[jour_valid] - m_v) ** 2)) / np.mean(m_v)
enregistrer("6.4 Sin/cos", f"ELM L={L_opt} + sin/cos", pred_cal, nrmse_cal_val,
             f"{L_opt + 5} param appris", t_cal, "a discuter")

# ============================ 6.5 GHI brut, sans ciel clair ============================
print("=== 6.5 GHI brut centre, sans ciel clair ===", flush=True)
mean_GHI_train = np.mean(G_reel[I_TRAIN])
GHI_c = G_reel - mean_GHI_train
Xg, yg, _ = construire_xy(GHI_c, P)
Xgn = Xg / np.std(GHI_c[I_TRAIN])
# AR(2) sur GHI brut
t0 = time.perf_counter()
Xt = Xg[lignes_train]
w = np.linalg.solve(Xt.T @ Xt, Xt.T @ yg[lignes_train])
t_ar_brut = time.perf_counter() - t0
cibles = np.arange(P, N)
pred_brut_ar = np.zeros(N)
pred_brut_ar[P:] = appliquer_regles(Xg[cibles - P] @ w + mean_GHI_train, h_sol[cibles])
# nRMSE validation
f_v = appliquer_regles(Xg[cibles_valid - P] @ w + mean_GHI_train, h_sol[cibles_valid])
m_v = G_reel[cibles_valid[jour_valid]]
nrmse_brut_ar_val = 100 * np.sqrt(np.mean((f_v[jour_valid] - m_v) ** 2)) / np.mean(m_v)
enregistrer("6.5 GHI brut", f"AR({P}) sans ciel clair", pred_brut_ar, nrmse_brut_ar_val,
             f"{P} param appris", t_ar_brut, "a discuter")
# ELM sur GHI brut (meme L/lambda/seed optimises en 6.1)
t0 = time.perf_counter()
W_in, b, beta = elm_train(Xgn, yg, lignes_train, L_opt, lam_opt, s_best)
t_elm_brut = time.perf_counter() - t0
yhat = elm_pred(Xgn, cibles, W_in, b, beta)
pred_brut_elm = np.zeros(N)
pred_brut_elm[P:] = appliquer_regles(yhat + mean_GHI_train, h_sol[cibles])
yhat_v = elm_pred(Xgn, cibles_valid, W_in, b, beta)
f_v = appliquer_regles(yhat_v + mean_GHI_train, h_sol[cibles_valid])
nrmse_brut_elm_val = 100 * np.sqrt(np.mean((f_v[jour_valid] - m_v) ** 2)) / np.mean(m_v)
enregistrer("6.5 GHI brut", f"ELM L={L_opt} sans ciel clair", pred_brut_elm, nrmse_brut_elm_val,
             f"{L_opt + 1} param appris", t_elm_brut, "a discuter")

# ============================ 6.6 Fenetre glissante (rolling AR) ============================
print("=== 6.6 Fenetre glissante (rolling training, AR) ===", flush=True)
LAM_R = 1e-3  # ridge de la mise a jour en ligne


def rolling_ar(Wf, cibles_range):
    """AR(p) re-estime a chaque heure sur les Wf dernieres cibles connues.
    Mise a jour en ligne de A = X'X + lambda*I et c = X'y (pas de recalcul complet)."""
    t0 = time.perf_counter()
    debut = cibles_range[0]
    # fenetre initiale : les Wf cibles precedant le debut de la plage
    rows0 = np.arange(debut - Wf - P, debut - P)  # lignes X des cibles [debut-Wf, debut-1]
    A = X[rows0].T @ X[rows0] + LAM_R * np.eye(P)
    c = X[rows0].T @ y[rows0]
    pred = np.zeros(N)
    for t in cibles_range:
        wr = np.linalg.solve(A, c)
        pred[t] = X[t - P] @ wr + avg_CSI + G_cs[t]
        # la cible t devient observee : on ajoute sa ligne et on retire la plus ancienne
        r_new = t - P
        r_old = t - Wf - P
        A += np.outer(X[r_new], X[r_new]) - np.outer(X[r_old], X[r_old])
        c += X[r_new] * y[r_new] - X[r_old] * y[r_old]
    pred = appliquer_regles(pred, h_sol)
    return pred, time.perf_counter() - t0


# Choix de W sur la validation 2006, mesure unique sur le test 2007 ensuite
W_mois = 730
candidats_W = {"1 mois": W_mois, "3 mois": 3 * W_mois, "6 mois": 6 * W_mois,
              "1 an": 8760, "2 ans": 2 * 8760}
val_W = {}
for nom, Wf in candidats_W.items():
    pred_w, _ = rolling_ar(Wf, cibles_valid)
    f = pred_w[cibles_valid[jour_valid]]
    m = G_reel[cibles_valid[jour_valid]]
    val_W[nom] = 100 * np.sqrt(np.mean((f - m) ** 2)) / np.mean(m)
    print(f"W = {nom} : nRMSE val {val_W[nom]:.2f} %", flush=True)
W_opt_nom = min(val_W, key=val_W.get)
pred_roll, t_roll = rolling_ar(candidats_W[W_opt_nom], cibles_test)
enregistrer("6.6 Fenetre glissante", f"AR({P}) rolling W={W_opt_nom}", pred_roll,
             val_W[W_opt_nom], f"{P} param appris", t_roll, "a discuter")

# ============================ Tableau des evolutions ============================
tab = pd.DataFrame(resultats)
fichier = DOSSIER_TABLEAUX / "Tableau_GHI_evolutions.csv"
tab.to_csv(fichier, sep=";", index=False)
print(f"\nTableau des evolutions enregistre : {fichier}")
print(tab.to_string(index=False))

# Figure : profil du meilleur modele (6.1) vs SP vs mesure, 3 jours d'ete 2007
tranche = cibles_test[24 * 190: 24 * 190 + 72]
plt.figure(figsize=(11, 4))
plt.plot(tranche - 9 * N_AN, G_reel[tranche], "k-", label="GHI mesuré")
plt.plot(tranche - 9 * N_AN, pred_ELM_opt[tranche], label="ELM optimise (6.1)")
plt.plot(tranche - 9 * N_AN, pred_SP[tranche], "--", label="Smart persistence")
plt.xlabel("heure dans le test 2007")
plt.ylabel("GHI (Wh/m²)")
plt.title("Etape 4 : ELM optimise vs smart persistence, 3 jours d'ete 2007")
plt.legend()
plt.tight_layout()
plt.savefig(DOSSIER_FIGURES / "ELM_optimise_vs_SP_2007.png", dpi=110)
plt.close()
print(f"Figure enregistree : {DOSSIER_FIGURES / 'ELM_optimise_vs_SP_2007.png'}")

from typing import Dict, List, Tuple

from matplotlib.ticker import ScalarFormatter

from fonctions_prevision import prevision_ar, construire_xy


class ReportFigures:
    WINDOW_HOURS: int = 72
    MONTH_EDGES: List[int] = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334, 365]
    MONTH_NAMES: List[str] = ["janv.", "févr.", "mars", "avr.", "mai", "juin", "juil.", "août", "sept.", "oct.", "nov.", "déc."]
    BLUE: str = "#0072B2"
    ORANGE: str = "#D55E00"
    LIGHT_ORANGE: str = "#E69F78"
    GREY: str = "#7f7f7f"
    LIGHT_GREY: str = "#bdbdbd"
    SKY: str = "#56B4E9"
    LABELS: Dict[str, str] = {
        "ELM L=100 + sin/cos": "ELM + sin/cos",
        "ELM L=100 lambda=1e-01 seed=23": "ELM optimisé (L = 100)",
        "ELM_base": "ELM de base (L = 50)",
        "AR(2) rolling W=1 an": "AR(2), fenêtre glissante 1 an",
        "ELM diff L=100": "ELM différencié",
        "AR(2)": "AR(2)",
        "SP": "Smart persistence",
        "AR(2) sans ciel clair": "AR(2) sans ciel clair",
        "ELM L=100 sans ciel clair": "ELM sans ciel clair",
        "P": "Persistance",
        "CS": "Ciel clair seul",
    }

    def __init__(self, measured: np.ndarray, clear_sky: np.ndarray, sun_height: np.ndarray,
                 centered_csi: np.ndarray, csi_mean: float, valid_targets: np.ndarray,
                 test_targets: np.ndarray, test_offset: int, train_end: int,
                 figures_dir: Path, tables_dir: Path) -> None:
        self.measured = measured
        self.clear_sky = clear_sky
        self.sun_height = sun_height
        self.centered_csi = centered_csi
        self.csi_mean = csi_mean
        self.valid_targets = valid_targets
        self.test_targets = test_targets
        self.test_offset = test_offset
        self.train_end = train_end
        self.figures_dir = figures_dir
        self.tables_dir = tables_dir
        plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                             "legend.frameon": False})

    @staticmethod
    def nrmse(measured: np.ndarray, forecast: np.ndarray) -> float:
        return 100 * np.sqrt(np.mean((forecast - measured) ** 2)) / np.mean(measured)

    def window(self, start: int) -> np.ndarray:
        return self.test_targets[start:start + self.WINDOW_HOURS]

    def save(self, fig: plt.Figure, file_name: str) -> None:
        fig.tight_layout()
        fig.savefig(self.figures_dir / file_name, dpi=110, bbox_inches="tight")
        plt.close(fig)

    def draw_window(self, ax: plt.Axes, start: int, curves: List[Tuple[str, np.ndarray, str, str, float]]) -> None:
        hours = self.window(start)
        for label, values, color, style, width in curves:
            ax.plot(np.arange(self.WINDOW_HOURS), values[hours], color=color, linestyle=style, linewidth=width, label=label)
        ax.set_xticks([0, 24, 48, 72])
        ax.set_xlabel("Heures depuis minuit du 1er jour")
        ax.set_ylabel("GHI horaire (Wh/m²)")

    def clear_sky_figure(self, starts: Dict[str, int], file_name: str) -> None:
        fig, axes = plt.subplots(1, len(starts), figsize=(11, 3.8))
        for ax, (title, start) in zip(axes, starts.items()):
            self.draw_window(ax, start, [("Mesure", self.measured, "black", "-", 1.6),
                                         ("Ciel clair (Solis)", self.clear_sky, self.SKY, "-", 1.6)])
            ax.set_title(title, loc="left")
        axes[0].legend(loc="upper center", bbox_to_anchor=(1.1, -0.25), ncol=2)
        self.save(fig, file_name)

    def season_profile_figure(self, start: int, forecasts: Dict[str, np.ndarray], file_name: str) -> None:
        fig, ax = plt.subplots(figsize=(7, 3.2))
        styles = {"Smart persistence": (self.GREY, "--", 1.3), "AR(2)": (self.BLUE, "-", 1.4),
                  "ELM optimisé": (self.ORANGE, "-", 1.4)}
        curves = [("Mesure", self.measured, "black", "-", 1.8)]
        curves += [(label, values, *styles[label]) for label, values in forecasts.items()]
        self.draw_window(ax, start, curves)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=len(curves))
        self.save(fig, file_name)

    def ar_validation_errors(self, max_order: int) -> List[float]:
        day = self.sun_height[self.valid_targets] >= 3
        truth = self.measured[self.valid_targets][day]
        errors = []
        for order in range(1, max_order + 1):
            inputs, targets, _ = construire_xy(self.centered_csi, order)
            rows = np.arange(order, self.train_end) - order
            forecast = prevision_ar(inputs, targets, self.valid_targets, rows, order,
                                    self.csi_mean, self.clear_sky, self.sun_height)
            errors.append(self.nrmse(truth, forecast[day]))
        return errors

    def ar_order_figure(self, errors: List[float], chosen: int, file_name: str) -> None:
        fig, ax = plt.subplots(figsize=(4.2, 3.4))
        orders = list(range(1, len(errors) + 1))
        ax.plot(orders, errors, "o-", color=self.BLUE)
        ax.plot(chosen, errors[chosen - 1], "o", markersize=14, markerfacecolor="none", color=self.BLUE)
        ax.set_xticks(orders[::2])
        ax.set_xlabel("Ordre p de l'AR")
        ax.set_ylabel("nRMSE validation 2006 (%)")
        self.save(fig, file_name)

    def neurons_figure(self, neuron_counts: List[int], errors: np.ndarray, chosen: int, file_name: str) -> None:
        fig, ax = plt.subplots(figsize=(4.2, 3.4))
        ax.plot(neuron_counts, errors, "o-", color=self.ORANGE)
        index = list(neuron_counts).index(chosen)
        ax.plot(chosen, errors[index], "o", markersize=14, markerfacecolor="none", color=self.ORANGE)
        ax.set_xscale("log")
        ax.set_xticks([5, 20, 100, 500])
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.minorticks_off()
        ax.set_xlabel("Neurones cachés L")
        ax.set_ylabel("nRMSE validation 2006 (%)")
        self.save(fig, file_name)

    def initialisations_figure(self, errors: np.ndarray, file_name: str) -> None:
        fig, ax = plt.subplots(figsize=(3.2, 3.4))
        jitter = np.random.default_rng(0).uniform(-0.12, 0.12, len(errors))
        ax.plot(jitter, errors, "o", color=self.LIGHT_ORANGE, markersize=4)
        ax.plot(jitter[np.argmin(errors)], errors.min(), "o", markersize=9, markerfacecolor="none", color="black")
        ax.hlines(np.median(errors), -0.3, 0.3, color="black", linewidth=2)
        ax.set_xlim(-0.5, 0.5)
        ax.set_xticks([])
        ax.set_xlabel(f"{len(errors)} initialisations")
        ax.set_ylabel("nRMSE validation 2006 (%)")
        self.save(fig, file_name)

    def monthly_table(self, forecasts: Dict[str, np.ndarray], file_name: str) -> pd.DataFrame:
        positions = np.arange(len(self.test_targets))
        month = np.searchsorted(self.MONTH_EDGES, positions // 24, side="right") - 1
        day = self.sun_height[self.test_targets] >= 3
        truth = self.measured[self.test_targets]
        rows = {}
        for label, values in forecasts.items():
            predicted = values[self.test_targets]
            rows[label] = [self.nrmse(truth[day & (month == m)], predicted[day & (month == m)]) for m in range(12)]
        table = pd.DataFrame(rows, index=self.MONTH_NAMES).T
        table.to_csv(self.tables_dir / file_name, sep=";", float_format="%.2f")
        return table

    def monthly_figure(self, table: pd.DataFrame, file_name: str) -> None:
        fig, ax = plt.subplots(figsize=(8, 3.6))
        styles = {"SP": ("Smart persistence", self.GREY, "--"), "AR(2)": ("AR(2)", self.BLUE, "-"),
                  "ELM": ("ELM optimisé", self.ORANGE, "-")}
        for key, (label, color, style) in styles.items():
            ax.plot(self.MONTH_NAMES, table.loc[key], "o", linestyle=style, color=color, label=label)
        ax.set_ylabel("nRMSE mensuel (%)")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=3)
        self.save(fig, file_name)

    def collect_scores(self, file_names: List[str]) -> List[Tuple[str, float]]:
        scores: Dict[str, float] = {}
        for file_name in file_names:
            table = pd.read_csv(self.tables_dir / file_name, sep=";")
            if "periode" in table.columns:
                table = table[table["periode"] == "jour (h>=3)"]
                scores.update(zip(table["modele"].replace({"AR": "AR(2)"}), table["nRMSE_%"]))
            else:
                scores.update(zip(table["modele"], table["nRMSE_test_%"]))
        return list(scores.items())

    def bar_color(self, name: str, is_best: bool) -> str:
        if name.startswith("ELM"):
            return self.ORANGE if is_best else self.LIGHT_ORANGE
        if name.startswith("AR"):
            return self.BLUE
        return self.GREY if name == "SP" else self.LIGHT_GREY

    def comparison_figure(self, file_names: List[str], file_name: str) -> None:
        scores = sorted(self.collect_scores(file_names), key=lambda item: item[1])
        names = [name for name, _ in scores]
        values = [value for _, value in scores]
        labels = [self.LABELS.get(name, name) for name in names]
        colors = [self.bar_color(name, index == 0) for index, name in enumerate(names)]
        reference = dict(scores)["SP"]
        fig, ax = plt.subplots(figsize=(8, 4.6))
        ax.barh(labels, values, color=colors)
        ax.axvline(reference, color="black", linestyle=":", linewidth=1)
        ax.text(reference + 0.4, -0.9, f"smart persistence : {reference:.1f}".replace(".", ","), fontsize=9, color=self.GREY)
        ax.text(values[0] - 0.4, 0, f"{values[0]:.1f}".replace(".", ","), color="white", fontweight="bold",
                ha="right", va="center")
        ax.invert_yaxis()
        ax.set_xlabel("nRMSE, test 2007, heures de jour (%)")
        self.save(fig, file_name)


figures = ReportFigures(G_reel, G_cs, h_sol, CSI_c, avg_CSI, cibles_valid, cibles_test,
                        9 * N_AN, 8 * N_AN, DOSSIER_FIGURES, DOSSIER_TABLEAUX)
pred_AR = np.zeros(N)
pred_AR[P:] = prevision_ar(X, y, np.arange(P, N), lignes_train, P, avg_CSI, G_cs, h_sol)
summer_start = 24 * 152
winter_start = 24 * 56
forecasts = {"Smart persistence": pred_SP, "AR(2)": pred_AR, "ELM optimisé": pred_ELM_opt}

figures.clear_sky_figure({"Été : 3 jours de juin 2007": summer_start, "Hiver : 3 jours de février 2007": winter_start},
                         "ciel_clair_vs_mesure_2007.png")
figures.season_profile_figure(summer_start, forecasts, "profils_2007_ete.png")
figures.season_profile_figure(winter_start, forecasts, "profils_2007_hiver.png")
figures.ar_order_figure(figures.ar_validation_errors(11), P, "choix_p_AR_validation2006.png")
figures.neurons_figure(Ls, Emin, L_opt, "ELM_grille_L.png")
figures.initialisations_figure(err, "ELM_50_initialisations.png")
monthly = figures.monthly_table({"SP": pred_SP, "AR(2)": pred_AR, "ELM": pred_ELM_opt}, "Tableau_GHI_mensuel_2007.csv")
figures.monthly_figure(monthly, "erreur_mensuelle_2007.png")
figures.comparison_figure(["Tableau_GHI_socle_2007.csv", "Tableau_GHI_ELM_base_2007.csv", "Tableau_GHI_evolutions.csv"],
                          "comparaison_modeles_2007.png")
