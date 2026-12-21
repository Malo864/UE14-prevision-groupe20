import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from pathlib import Path


# ---------------- Paramètres ----------------
# Tous les fichiers produits (figures, résultats) sont écrits dans le dossier du
# script, quel que soit le répertoire depuis lequel le script est lancé.
DOSSIER_SCRIPT = Path(__file__).resolve().parent
DOSSIER_TABLEAUX= Path(__file__).resolve().parents[3] / "Resultats" / "tableaux"
FICHIER_MESURE = DOSSIER_SCRIPT / "GLO_ajaccio.txt"
FICHIER_SORTIE_CSV = DOSSIER_SCRIPT / "G_clearsky_h.csv"
FICHIER_SORTIE_NPZ = DOSSIER_SCRIPT / "G_clearsky_h.npz"


def figure(nom):
    # Chemin complet vers la figure, dans le dossier du script
    return str(DOSSIER_TABLEAUX / nom)
ANNEE_VALID = "2005"                 
FACTEUR_J_CM2_H_TO_W_M2 = 1/0.36

PHI = np.deg2rad(41.92)              
ALTITUDE = 5.0                      
ESC = 1367.0                         
N_JOUR, N_H = 365, 24
N_TOT = N_JOUR * N_H                 
W_INIT, AOD_INIT = 0.5, 0.15         
JOUR_ETE, JOUR_HIVER = 196, 15       

# Coefficients de Solis par zone 
PARAM = {
    1: dict(a1=0.34694, b1=0.56603, c1=1.19044, d1=0.03731, e1=1.07856, f1=0.0082, g1=0.04082,
            a4=-1.1895, b4=-0.0618, c4=-0.0105, d4=-0.269, e4=-0.0439, f4=-0.0083, g4=-0.0117, h4=-0.0912,
            a5=-0.0185, b5=0.24449, c5=-0.2477, d5=0.3748),
    2: dict(a1=0.8445, b1=0.409209, c1=1.288, d1=0.01, e1=1.075, f1=0.01, g1=0.027,
            a4=-1.42, b4=-0.09, c4=-0.01, d4=-0.26, e4=-0.05, f4=-0.01, g4=-0.02, h4=-0.07,
            a5=-0.02, b5=0.385, c5=-0.39, d5=0.374),
    3: dict(a1=0.2714, b1=0.614, c1=1.181, d1=0.043, e1=1.079, f1=0.008, g1=0.044,
            a4=-1.13, b4=-0.06, c4=-0.01, d4=-0.27, e4=-0.04, f4=-0.01, g4=-0.01, h4=-0.09,
            a5=-0.02, b5=0.228, c5=-0.24, d5=0.374),
}

# =======================================================================
# Lecture des mesures
# ========================================================================
def lire_ghi(fichier):
    dates, vals = [], []
    with open(fichier, encoding="latin-1") as f:
        for ligne in f:
            p = ligne.strip().split(";")
            dates.append(p[1].strip())
            vals.append(float(p[2]))
    return np.array(dates), np.array(vals) * FACTEUR_J_CM2_H_TO_W_M2

dates, ghi_all = lire_ghi(FICHIER_MESURE)
mask_val = np.char.startswith(dates, ANNEE_VALID)
mes_valid = ghi_all[mask_val]
assert mes_valid.size == N_TOT, f"Attendu {N_TOT} heures, obtenu {mes_valid.size}"
print(f"Année {ANNEE_VALID} : de {dates[mask_val][0]} à {dates[mask_val][-1]} ({mes_valid.size} h)")

# ================================================================
# Étapes 1 à 3 : angles journaliers et horaires
# ============================================================
j = np.arange(1, N_JOUR + 1)
E0_j = 1 + 0.033 * np.cos(2 * np.pi * j / 365)            # (r0/r)^2
delta_j = np.deg2rad(23.45 * np.sin(2 * np.pi * (284 + j) / 365))

i_h = np.arange(1, N_H + 1)
omega_1 = np.deg2rad((i_h - 12.5) * 15)                    # angle horaire, 24 valeurs

# Vecteurs horaires 365x24 : index k = (jour-1)*24 + (heure-1)
E0_h = np.repeat(E0_j, N_H)
delta_h = np.repeat(delta_j, N_H)
omega_h = np.tile(omega_1, N_JOUR)

fig, ax = plt.subplots(3, 1, figsize=(9, 8))
ax[0].plot(j, E0_j); ax[0].set_title("Étape 1 : (r0/r)² (sans unité)"); ax[0].set_xlabel("jour")
ax[1].plot(j, np.rad2deg(delta_j)); ax[1].set_title("Étape 1 : déclinaison (°)"); ax[1].set_xlabel("jour")
ax[2].plot(i_h, np.rad2deg(omega_1), "o-"); ax[2].set_title("Étape 2 : angle horaire (°)"); ax[2].set_xlabel("heure")
plt.tight_layout()
plt.savefig(figure("etape1_2.png"), dpi=110)
plt.close()

# ===================================================================
# Étape 4 : hauteur solaire h (°) sur 8760 heures
# ==================================================================
sin_h = np.sin(PHI) * np.sin(delta_h) + np.cos(PHI) * np.cos(delta_h) * np.cos(omega_h)
h_sol = np.rad2deg(np.arcsin(np.clip(sin_h, -1, 1)))

plt.figure(figsize=(10, 4))
plt.plot(h_sol[:24 * 7])
plt.title("Étape 4 : hauteur solaire, 7 premiers jours (°)")
plt.xlabel("heure")
plt.ylabel("h (°)")
plt.tight_layout()
plt.savefig(figure("etape4_hauteur.png"), dpi=110)
plt.close()

# ============================================================
# Étape 5 : rayonnement hors atmosphère H0 (négatif -> 0)
# ==============================================================
H0 = np.maximum(E0_h * ESC * sin_h, 0.0)

plt.figure(figsize=(10, 4))
plt.plot(H0[:24 * 7])
plt.title("Étape 5 : H0, 7 premiers jours (W/m²)")
plt.xlabel("heure")
plt.ylabel("H0 (W/m²)")
plt.tight_layout()
plt.savefig(figure("etape5_H0.png"), dpi=110)
plt.close()

# ==============================================================
# Étape 6 : modèle de ciel clair Solis
# ============================================================
LN_PP0 = -ALTITUDE / (288 * 29.263)                        # ln(p/p0)

def ghi_modele(zone, w, aod):
    p = PARAM[zone]
    lw = np.log(w)
    I0p = H0 * (p["a1"]*w**p["b1"]*aod**2 +p["c1"]*w**p["d1"] * aod + p["e1"] * w**p["f1"]) \
          + p["g1"] * LN_PP0
    tau = -((p["a4"] +p["b4"] *lw+p["c4"] * lw**2) * aod
            + (p["d4"] + p["e4"] * lw + p["f4"] * lw**2)
            + (p["g4"]* w + p["h4"])*LN_PP0)
    g = p["a5"]* lw+(p["b5"] *aod**2+p["c5"] * aod + p["d5"])
    s = np.maximum(sin_h, 1e-6)
    G = I0p * np.exp(-tau/s**g)
    G = np.where(h_sol < 3,0.0, G)                        # nuit : h < 3°
    return np.maximum(G, 0.0)

def tracer_jour(jour, titre, nom):
    k = slice((jour - 1) * 24, jour * 24)
    plt.figure(figsize=(9,4))
    for z in (1,2,3):
        plt.plot(ghi_modele(z, W_INIT, AOD_INIT)[k], "--", label=f"modèle zone {z}")
    plt.plot(mes_valid[k], "k-o", label=f"mesure {ANNEE_VALID}")
    plt.title(titre)
    plt.xlabel("heure")
    plt.ylabel("GHI (W/m²)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figure(nom), dpi=110)
    plt.close()

tracer_jour(JOUR_ETE, f"Étape 6 : journée d'été {ANNEE_VALID} (w={W_INIT}, aod={AOD_INIT})", "etape6_ete.png")
tracer_jour(JOUR_HIVER, f"Étape 6 : journée d'hiver {ANNEE_VALID}", "etape6_hiver.png")

# ==============================================================
# Étape 7 : nMAE annuelle par zone
# ==================================================================
def nmae(model, mes):
    return 100 *np.mean(np.abs(model - mes))/np.mean(mes)

erreurs_zone = {}
for z in (1, 2, 3):
    erreurs_zone[z] = nmae(ghi_modele(z, W_INIT, AOD_INIT), mes_valid)
    alerte = " -> erreur importante (> 30 %)" if erreurs_zone[z] > 30 else ""
    print(f"Zone {z} : nMAE = {erreurs_zone[z]:.2f} %{alerte}")

zone_opt = min(erreurs_zone, key=erreurs_zone.get)
print(f"Meilleure zone : {zone_opt}")

# ============================================================
# Étape 8 : optimisation de w et aod
# ============================================================

W_BORNES = (0.01, 10.0)     # cm, eau précipitable
AOD_BORNES = (0.01, 1.0)    # sans unité

def critere(w, aod):
    return nmae(ghi_modele(zone_opt, w, aod), mes_valid)

# --- Référence séquentielle (grille), conservée pour comparaison ---
ws = np.round(np.arange(W_BORNES[0], W_BORNES[1] + 1e-9, 0.01), 2)
aods = np.round(np.arange(AOD_BORNES[0], AOD_BORNES[1] + 1e-9, 0.01), 2)

# Ordre 1 : w puis aod
err_w = np.array([critere(w, AOD_INIT) for w in ws])
w_seq1 = ws[np.argmin(err_w)]
err_aod = np.array([critere(w_seq1, a) for a in aods])
aod_seq1 = aods[np.argmin(err_aod)]
err_seq1 = err_aod.min()

# Ordre 2 : aod puis w
err_aod2 = np.array([critere(W_INIT, a) for a in aods])
aod_seq2 = aods[np.argmin(err_aod2)]
err_w2 = np.array([critere(w, aod_seq2) for w in ws])
w_seq2 = ws[np.argmin(err_w2)]
err_seq2 = err_w2.min()

print(f"Séquentiel w puis aod : w = {w_seq1:.2f}, aod = {aod_seq1:.2f}, nMAE = {err_seq1:.3f} %")
print(f"Séquentiel aod puis w : w = {w_seq2:.2f}, aod = {aod_seq2:.2f}, nMAE = {err_seq2:.3f} %")

# --- Optimisation conjointe : Nelder–Mead sur (w, aod), bornes natives ---
departs = [(0.5, 0.15), (0.2, 0.05), (1.0, 0.30), (2.0, 0.10),
           (4.0, 0.50), (0.8, 0.80), (3.0, 0.03)]

best = None
for w0, a0 in departs:
    res = minimize(lambda q: critere(q[0], q[1]), x0=[w0, a0],
                   method="Nelder-Mead", bounds=[W_BORNES, AOD_BORNES],
                   options={"xatol": 1e-4, "fatol": 1e-6, "maxfev": 2000})
    print(f"Départ ({w0:.2f}, {a0:.2f}) -> w = {res.x[0]:.3f}, "
          f"aod = {res.x[1]:.3f}, nMAE = {res.fun:.3f} %")
    if best is None or res.fun < best.fun:
        best = res

w_opt, aod_opt = best.x
err_conj = best.fun

# --- Comparaison et contrôle physique ---
err_seq_best = min(err_seq1, err_seq2)
print(f"\nConjoint : w = {w_opt:.3f} cm, aod = {aod_opt:.3f}, nMAE = {err_conj:.3f} %")
print(f"Gain vs meilleur séquentiel : {err_seq_best - err_conj:+.3f} points de nMAE")

# ============================================================
# Étape 9 : GHI ciel clair final et sauvegarde
# ============================================================
G_clearsky_h = ghi_modele(zone_opt, w_opt, aod_opt)
np.savez(FICHIER_SORTIE_NPZ, G_clearsky_h=G_clearsky_h, h_sol=h_sol)
np.savetxt(FICHIER_SORTIE_CSV, np.column_stack([G_clearsky_h, h_sol]),
           delimiter=";", header="G_clearsky_h(W/m2);h_sol(deg)", comments="")
print("Fichiers enregistrés : G_clearsky_h.npz (relecture : np.load) et G_clearsky_h.csv")
