from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# 1. Configuration globale Matplotlib & chemins
# ---------------------------------------------------------------------------
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
plt.rcParams["axes.linewidth"] = 0.8

# À adapter si tu exécutes le script depuis un autre dossier
RACINE = Path(__file__).resolve().parents[2] if "code" in Path(__file__).parts else Path(".")
DOSSIER_TAB = RACINE / "Resultats" / "final" / "tableaux"
DOSSIER_OUT = RACINE / "Resultats" / "final" / "audit_matplotlib"
DOSSIER_OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 2. Chargement des tableaux de référence
# ---------------------------------------------------------------------------
socle = pd.read_csv(DOSSIER_TAB / "Tableau_GHI_socle_2007.csv", sep=";")
elm_base = pd.read_csv(DOSSIER_TAB / "Tableau_GHI_ELM_base_2007.csv", sep=";")
evol = pd.read_csv(DOSSIER_TAB / "Tableau_GHI_evolutions.csv", sep=";")
mens = pd.read_csv(DOSSIER_TAB / "Tableau_GHI_mensuel_2007.csv", sep=";", index_col=0)

df_jour = pd.concat(
    [
        socle[socle["periode"] == "jour (h>=3)"],
        elm_base[(elm_base["periode"] == "jour (h>=3)") & (elm_base["modele"] == "ELM_base")],
    ],
    ignore_index=True,
)
df_all = pd.concat(
    [
        socle[socle["periode"] == "toutes_heures"],
        elm_base[(elm_base["periode"] == "toutes_heures") & (elm_base["modele"] == "ELM_base")],
    ],
    ignore_index=True,
)

# ---------------------------------------------------------------------------
# 3. Figure 1 — Skill Score (SS) & Ratio nRMSE / nMAE (Jour vs Toutes heures)
# ---------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=180)
fig.patch.set_facecolor("white")

models_order = ["CS", "P", "SP", "AR", "ELM_base"]
ss_jour = [df_jour.loc[df_jour["modele"] == m, "SS"].values[0] for m in models_order]
ss_all = [df_all.loc[df_all["modele"] == m, "SS"].values[0] for m in models_order]

x = np.arange(len(models_order))
w = 0.36
b1 = ax1.bar(x - w / 2, ss_jour, width=w, label="Jour (h ≥ 3)", color="#2563EB", zorder=3)
b2 = ax1.bar(x + w / 2, ss_all, width=w, label="Toutes heures", color="#0EA5E9", alpha=0.75, zorder=3)
ax1.axhline(0, color="#334155", linewidth=1.0, zorder=4)
ax1.set_xticks(x)
ax1.set_xticklabels(models_order, fontweight="bold")
ax1.set_ylabel("Skill Score (réf. Smart Persistence)")
ax1.set_title("A. Skill Score (SS) — Jour vs Toutes heures", fontweight="bold", pad=10)
ax1.set_ylim(-0.75, 0.16)
ax1.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)
ax1.legend(loc="upper left", frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0")

for bars in (b1, b2):
    for bar in bars:
        h = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            h + (0.02 if h >= 0 else -0.02),
            f"{h:+.2f}",
            ha="center",
            va="bottom" if h >= 0 else "top",
            fontsize=8,
            color="#0F172A",
        )

ratio_jour = [
    df_jour.loc[df_jour["modele"] == m, "nRMSE_%"].values[0]
    / df_jour.loc[df_jour["modele"] == m, "nMAE_%"].values[0]
    for m in models_order
]
ratio_all = [
    df_all.loc[df_all["modele"] == m, "nRMSE_%"].values[0]
    / df_all.loc[df_all["modele"] == m, "nMAE_%"].values[0]
    for m in models_order
]

ax2.plot(models_order, ratio_jour, marker="o", linewidth=2.4, color="#D97706", label="Jour (h ≥ 3)")
ax2.plot(models_order, ratio_all, marker="s", linewidth=2.4, linestyle="--", color="#7C3AED", label="Toutes heures")
for i, (rj, ra) in enumerate(zip(ratio_jour, ratio_all)):
    ax2.annotate(f"{rj:.2f}", (i, rj), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, color="#92400E")
    ax2.annotate(f"{ra:.2f}", (i, ra), textcoords="offset points", xytext=(0, -15), ha="center", fontsize=8.5, color="#5B21B6")

ax2.set_ylabel("Ratio nRMSE / nMAE")
ax2.set_title("B. Sensibilité aux extrêmes (nRMSE / nMAE)", fontweight="bold", pad=10)
ax2.set_ylim(1.10, 2.38)
ax2.grid(True, linestyle="--", alpha=0.45)
ax2.legend(loc="upper left", frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0")

fig.suptitle("Ajaccio 2007 — Nouvel audit du socle GHI (Skill Score & pondération des extrêmes)", fontsize=13, fontweight="bold", y=0.98)
fig.text(0.5, 0.01, "Source : Tableau_GHI_socle_2007.csv & Tableau_GHI_ELM_base_2007.csv (généré Matplotlib)", ha="center", fontsize=8.5, color="#64748B")
plt.tight_layout(rect=[0, 0.04, 1, 0.93])
plt.savefig(DOSSIER_OUT / "fig1_socle_radar_ss_nice.png", dpi=180)
plt.close()

# ---------------------------------------------------------------------------
# 4. Figure 2 — Frontière précision / temps d'apprentissage (évolutions GHI)
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(11.8, 6.2), dpi=180)
fig.patch.set_facecolor("white")

evol_plot = evol.copy()
evol_plot["short"] = evol_plot["evolution"].str.replace(r"^\d+\.\d+\s+", "", regex=True)
sizes = np.clip((1.05 - evol_plot["NICE_test"]) * 1500, 140, 850)

sc = ax.scatter(
    evol_plot["temps_apprentissage_s"],
    evol_plot["nRMSE_test_%"],
    s=sizes,
    c=evol_plot["nMBE_test_%"],
    cmap="RdBu_r",
    vmin=-3.5,
    vmax=3.5,
    edgecolors="#0F172A",
    linewidth=1.2,
    alpha=0.92,
    zorder=3,
)

for _, row in evol_plot.iterrows():
    label = row["short"]
    x_pos = row["temps_apprentissage_s"]
    y_pos = row["nRMSE_test_%"]
    if label == "Sin/cos":
        tx, ty = x_pos * 0.45, y_pos - 0.95
    elif label == "ELM optimise":
        tx, ty = x_pos * 0.42, y_pos - 0.35
    elif label == "Differenciation":
        tx, ty = x_pos * 0.35, y_pos + 0.95
    elif label == "ELM L=100 sans ciel clair":
        tx, ty = x_pos * 0.55, y_pos + 0.75
    else:
        tx, ty = x_pos * 2.5, y_pos - 0.70

    ax.annotate(
        f"{label}\n(NICE={row['NICE_test']:.3f}, MBE={row['nMBE_test_%']:+.2f}%)",
        xy=(x_pos, y_pos),
        xytext=(tx, ty),
        fontsize=8,
        ha="center",
        arrowprops=dict(arrowstyle="->", color="#475569", lw=0.8),
        bbox=dict(boxstyle="round,pad=0.22", fc="#F8FAFC", ec="#CBD5E1", alpha=0.95),
    )

cbar = plt.colorbar(sc, ax=ax, pad=0.02)
cbar.set_label("Biais test nMBE (%)", fontsize=9.5)
ax.set_xscale("symlog", linthresh=0.05)
ax.set_xlim(0, 0.5)
ax.set_ylim(18.0, 28.0)
ax.set_xlabel("Temps d’apprentissage (s, échelle symlog)")
ax.set_ylabel("nRMSE test (%)")
ax.set_title("Frontière précision / temps d’apprentissage des évolutions GHI (taille ∝ 1 − NICE)", fontweight="bold", pad=12)
ax.grid(True, linestyle="--", alpha=0.45, zorder=0)
fig.text(0.5, 0.01, "Source : Tableau_GHI_evolutions.csv (généré Matplotlib)", ha="center", fontsize=8.5, color="#64748B")
plt.tight_layout(rect=[0, 0.04, 1, 0.97])
plt.savefig(DOSSIER_OUT / "fig2_evolutions_pareto_temps.png", dpi=180)
plt.close()

# ---------------------------------------------------------------------------
# 5. Figure 3 — Gains mensuels relatifs (%) vs SP + heatmap des écarts
# ---------------------------------------------------------------------------
gain_ar = (mens.loc["SP"] - mens.loc["AR(2)"]) / mens.loc["SP"] * 100.0
gain_elm = (mens.loc["SP"] - mens.loc["ELM"]) / mens.loc["SP"] * 100.0

fig, (ax1, ax2) = plt.subplots(
    2, 1, figsize=(11.8, 7.0), dpi=180, sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]}
)
fig.patch.set_facecolor("white")

months = list(mens.columns)
xm = np.arange(len(months))
wm = 0.36

ax1.bar(xm - wm / 2, gain_ar.values, width=wm, label="Gain AR(2) vs SP (%)", color="#3B82F6", zorder=3)
ax1.bar(xm + wm / 2, gain_elm.values, width=wm, label="Gain ELM vs SP (%)", color="#10B981", zorder=3)
ax1.axhline(
    gain_elm.mean(),
    color="#047857",
    linestyle="--",
    linewidth=1.3,
    label=f"Moyenne gain ELM : {gain_elm.mean():.2f}%",
)
ax1.set_ylim(0, 12.2)
ax1.set_ylabel("Réduction relative nRMSE (%)")
ax1.set_title("Gains mensuels relatifs de AR(2) et ELM par rapport à Smart Persistence (Ajaccio 2007)", fontweight="bold", pad=10)
ax1.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)
ax1.legend(loc="upper center", ncol=3, frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0")

for i, ge in enumerate(gain_elm.values):
    ax1.text(i + wm / 2, ge + 0.25, f"{ge:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#065F46")

diff_mat = np.vstack(
    [
        (mens.loc["ELM"] - mens.loc["SP"]).values,
        (mens.loc["AR(2)"] - mens.loc["SP"]).values,
        (mens.loc["ELM"] - mens.loc["AR(2)"]).values,
    ]
)
im = ax2.imshow(diff_mat, cmap="coolwarm_r", aspect="auto", vmin=-3.5, vmax=1.0)
ax2.set_yticks([0, 1, 2])
ax2.set_yticklabels(["ELM − SP", "AR(2) − SP", "ELM − AR(2)"], fontweight="bold")
ax2.set_xticks(xm)
ax2.set_xticklabels(months, fontweight="bold")

for r in range(3):
    for c in range(len(months)):
        ax2.text(c, r, f"{diff_mat[r, c]:+.2f}", ha="center", va="center", fontsize=8.5, color="#0F172A", fontweight="bold")

cbar2 = plt.colorbar(im, ax=ax2, orientation="horizontal", pad=0.35, fraction=0.14)
cbar2.set_label("Écart absolu de nRMSE (points %)", fontsize=8.5)
fig.text(0.5, 0.01, "Source : Tableau_GHI_mensuel_2007.csv (généré Matplotlib)", ha="center", fontsize=8.5, color="#64748B")
plt.tight_layout(rect=[0, 0.03, 1, 0.98])
plt.savefig(DOSSIER_OUT / "fig3_gain_mensuel_elm_vs_sp.png", dpi=180)
plt.close()

# ---------------------------------------------------------------------------
# 6. Export du tableau CSV consolidé
# ---------------------------------------------------------------------------
gain_df = pd.DataFrame(
    {
        "mois": months,
        "SP_nRMSE_%": mens.loc["SP"].values,
        "AR2_nRMSE_%": mens.loc["AR(2)"].values,
        "ELM_nRMSE_%": mens.loc["ELM"].values,
        "gain_AR2_vs_SP_%": np.round(gain_ar.values, 2),
        "gain_ELM_vs_SP_%": np.round(gain_elm.values, 2),
        "delta_ELM_moins_AR2_pts": np.round((mens.loc["ELM"] - mens.loc["AR(2)"]).values, 2),
    }
)
gain_df.to_csv(DOSSIER_OUT / "tableau_synthese_matplotlib_ghi_2007.csv", sep=";", index=False)

print(f"Terminé. Fichiers générés dans : {DOSSIER_OUT}")
