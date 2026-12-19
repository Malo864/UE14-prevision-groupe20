# %% [markdown]
# # Prévision du GHI à H+1 — Ajaccio
#
# Présentation générale du code et méthodologie
#
# L'objectif de ce notebook est de prévoir le rayonnement solaire global horizontal (GHI) à un horizon d'une heure, en combinant le modèle physique Solis et un modèle de Machine Learning entraîné sur le CSI.
#
# Contrairement au découpage proposé dans le sujet, les données d'entraînement et de validation sont regroupées sur la période 1998–2006 afin de réaliser une validation croisée temporelle (Time Series Cross-Validation) à trois folds, avec une fenêtre d'apprentissage croissante. L'année 2007 est exclusivement réservée au test final, tandis que l'année 2008 n'est pas utilisée.
#
# Un GAP de X heures est introduit entre les ensembles d'entraînement et de validation, ainsi qu'entre l'ensemble de développement et le test. Cette séparation permet d'éviter le chevauchement des fenêtres temporelles pour les ordres p inférieurs ou égaux à X. Le modèle Solis et les paramètres de standardisation sont ajustés indépendamment sur les données d'apprentissage de chaque fold afin d'éviter toute fuite de données (Data Leakage).
#
# Les hyperparamètres sont sélectionnés par Grid Search en minimisant la nRMSE moyenne obtenue en validation croisée. Une fois la meilleure configuration identifiée, l'ensemble du pipeline est réentraîné sur les données de développement, avant d'être évalué sur le test indépendant de 2007. Les erreurs sont calculées sur le GHI reconstruit, après application des contraintes physiques de positivité et de nullité nocturne.
#
# Guide d'utilisation
#
# L'utilisateur peut personnaliser ses expérimentations en modifiant les paramètres suivants :
#
# Bloc 1 — Découpage des données : GAP pour la séparation temporelle et N_SPLITS pour le nombre de folds de validation croisée.
#
# Bloc 3 — Feature Engineering : MAX_LAGS pour définir le nombre maximal de retards temporels disponibles.
#
# Bloc 4 — Modélisation : activer ou désactiver la Grid Search avec GRID_AR ou GRID_ELM. Les dictionnaires AR_GRID et ELM_GRID permettent de définir les hyperparamètres à explorer, tandis que AR_MANUEL et ELM_MANUEL permettent d'imposer une configuration particulière.
#
# Bloc 5 — Évaluation : calcul automatique des métriques sur le jeu de test et comparaison avec les modèles de référence.
#
# Bloc 6 — Visualisation : choix de la période d'affichage avec DEBUT et NB_JOURS, et du modèle avec MODELE_A_TRACER.
#

# %% [markdown]
# ## 1 — Lecture et découpage des données
# 1998–2006 : développement (apprentissage + validation croisée), moins les X dernières heures. 2007 : test indépendant. 2008 : ignoré.
#
# Chaque ligne représente l'heure qui **se termine** à l'horodatage indiqué. Ainsi le 01/01/2007 à 01 h correspond à la première heure de 2007. Le fichier omet des heures lors des années bissextiles.

# %%
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from sklearn.model_selection import TimeSeriesSplit, ParameterGrid
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from threadpoolctl import threadpool_limits
from IPython.display import display

FICHIER = Path("GLO_ajaccio.txt")
HEURES_AN = 8760
GAP = 72
N_SPLITS = 3

raw = pd.read_csv(FICHIER, sep=";", header=None, usecols=[0, 1, 2],
                  names=["station", "date", "GHI_J_cm2"])
dates = pd.DatetimeIndex(pd.to_datetime(raw["date"].astype(str), format="%Y%m%d%H"),
                         name="fin_heure")
assert len(raw) == 11 * HEURES_AN and dates.is_monotonic_increasing and dates.is_unique
assert raw["GHI_J_cm2"].notna().all() and (raw["GHI_J_cm2"] >= 0).all()
ghi = raw["GHI_J_cm2"].to_numpy(dtype=float) / 0.36  # Wh/m²

TEST_START = 9 * HEURES_AN
TEST_STOP = 10 * HEURES_AN
DEV_STOP = TEST_START - GAP
assert dates[TEST_START] == pd.Timestamp("2007-01-01 01:00")
assert dates[TEST_STOP - 1] == pd.Timestamp("2008-01-01 00:00")

# Indices des cibles, et non des instants d'émission.
cv = TimeSeriesSplit(n_splits=N_SPLITS, test_size=HEURES_AN, gap=GAP)
folds = list(cv.split(np.arange(DEV_STOP)))

def periode(nom, start, stop):
    return [nom, dates[start], dates[stop - 1], stop - start]

display(pd.DataFrame([
    periode("Développement", 0, DEV_STOP),
    periode("Gap (hors apprentissage/test)", DEV_STOP, TEST_START),
    periode("Test 2007", TEST_START, TEST_STOP),
    periode("Ignoré", TEST_STOP, len(ghi))
], columns=["Bloc", "Première fin d'heure", "Dernière fin d'heure", "N"]))
for k, (tr, va) in enumerate(folds, 1):
    print(f"Fold {k} : train jusqu'à {dates[tr[-1]]} | validation {dates[va[0]]} → {dates[va[-1]]}")
    assert va[0] - tr[-1] - 1 == GAP

# %% [markdown]
# ## 2 — Modèle physique Solis
# On calcule la géométrie solaire sur une année de 365 jours, au milieu de chaque heure en temps solaire simplifié, puis on la répète conformément au sujet. Les paramètres atmosphériques sont ajustés en minimisant la nMAE du ciel clair (toutes heures). On choisit d'abord la zone avec w=0,5 et aod=0,15, puis on optimise les deux paramètres simultanément dans les bornes du sujet. Le ciel clair n'est pas un plafond garanti.
#
# Pour empêcher une fuite de données, on ajuste Solis **séparément pour chaque fold**, avec ses seules mesures d'apprentissage. Le Solis final utilise l'ensemble du bloc développement, sans le gap ni 2007. La géométrie future est déterministe et donc connue à l'avance.

# %%
# Paramètres des zones du PDF, p. 4 : groupes 1, 4 et 5.
ZONES = {
    "rurale": ([.34694, .56603, 1.19044, .03731, 1.07856, .0082, .04082],
               [-1.1895, -.0618, -.0105, -.269, -.0439, -.0083, -.0117, -.0912],
               [-.0185, .24449, -.2477, .3748]),
    "maritime": ([.8445, .409209, 1.288, .01, 1.075, .01, .027],
                 [-1.42, -.09, -.01, -.26, -.05, -.01, -.02, -.07],
                 [-.02, .385, -.39, .374]),
    "tropospherique": ([.2714, .614, 1.181, .043, 1.079, .008, .044],
                       [-1.13, -.06, -.01, -.27, -.04, -.01, -.01, -.09],
                       [-.02, .228, -.24, .374])
}
LATITUDE, ALTITUDE = 41.6, 4
j = np.repeat(np.arange(1, 366), 24)
i = np.tile(np.arange(1, 25), 365)
E0 = 1 + .033 * np.cos(2 * np.pi * j / 365)
delta = np.deg2rad(23.45 * np.sin(2 * np.pi * (284 + j) / 365))
omega = np.deg2rad((i - 12.5) * 15)
phi = np.deg2rad(LATITUDE)
sin_h = np.sin(phi) * np.sin(delta) + np.cos(phi) * np.cos(delta) * np.cos(omega)
h_annee = np.rad2deg(np.arcsin(np.clip(sin_h, -1, 1)))
H0 = 1367 * E0 * np.maximum(sin_h, 0)  # valeur moyenne approx. sur 1 h
h_sol = np.tile(h_annee, 11)

def solis(zone, w, aod):
    (a1,b1,c1,d1,e1,f1,g1), (a4,b4,c4,d4,e4,f4,g4,h4), (a5,b5,c5,d5) = ZONES[zone]
    log_w = np.log(w)
    log_p = -ALTITUDE / (288 * 29.263)
    I0 = H0 * (a1*w**b1*aod**2 + c1*w**d1*aod + e1*w**f1) + g1*log_p
    tau = -((a4+b4*log_w+c4*log_w**2)*aod + (d4+e4*log_w+f4*log_w**2)
            + (g4*w+h4)*log_p)
    g = a5*log_w + b5*aod**2 + c5*aod + d5
    cs = np.zeros(HEURES_AN)
    jour = sin_h > 0
    cs[jour] = np.maximum(0, I0[jour] * np.exp(-tau / sin_h[jour]**g))
    return cs

def calibrer_solis(indices_train):
    m = ghi[indices_train]
    positions = indices_train % HEURES_AN
    def erreur(zone, w, aod):
        return 100 * np.mean(np.abs(solis(zone, w, aod)[positions] - m)) / m.mean()
    initial = {zone: erreur(zone, .5, .15) for zone in ZONES}
    zone = min(initial, key=initial.get)
    opt = minimize(lambda q: erreur(zone, *q), x0=[.5, .15],
                   method="Powell", bounds=[(.01, 10), (.01, 1)])
    w, aod = opt.x if opt.fun <= initial[zone] else (.5, .15)
    params = {"zone": zone, "w": w, "aod": aod,
              "nMAE calibration (%)": erreur(zone, w, aod),
              "optimisation convergee": bool(opt.success)}
    return np.tile(solis(zone, w, aod), 11), params

# Solis final, puis un Solis indépendant par fold (aucune mesure de validation utilisée).
cs_final, params_solis = calibrer_solis(np.arange(DEV_STOP))
cs_folds = [calibrer_solis(tr) for tr, va in folds]
display(pd.DataFrame([params_solis], index=["Solis final"]))
display(pd.DataFrame([params for _, params in cs_folds],
                     index=[f"Fold {k}" for k in range(1, N_SPLITS+1)]))

# %% [markdown]
# ## 3 — Feature engineering : CSI et retards
# Pour une cible à l'instant $s=t+1$, les entrées sont $CSI(t), CSI(t-1),\ldots, CSI(t-p+1)$ et la sortie est $CSI(t+1)$. Le CSI est additif : GHI − ciel clair. On préconstruit X retards et on sélectionne les p premiers dans chaque modèle. Les candidats sont évalués sur les mêmes heures, même quand p change.
#
# Les arbres du Random Forest n'ont pas besoin de centrage ni de standardisation des entrées. Le CSI est donc utilisé directement, sans modifier la construction des features. Les X h du gap ne sont pas des cibles d'apprentissage ni de validation/test, mais leurs mesures passées peuvent être utilisées comme contexte de la première prévision : elles sont connues au moment de la prévision.

# %%
MAX_LAGS = 72
P_EXEMPLE = 6
LAG_COLS = [f"CSI_lag{k}" for k in range(1, MAX_LAGS + 1)]

def make_features(cs, stop):
    df = pd.DataFrame({"GHI": ghi[:stop], "GHIcs": cs[:stop],
                       "h": h_sol[:stop]}, index=dates[:stop])
    df["CSI"] = df["GHI"] - df["GHIcs"]
    for k in range(1, MAX_LAGS + 1):
        df[f"CSI_lag{k}"] = df["CSI"].shift(k)
    # Écarter les lignes dont les retards traversent une interruption horaire.
    continu = df.index.to_series().diff(MAX_LAGS).eq(pd.Timedelta(hours=MAX_LAGS))
    df.loc[~continu, LAG_COLS] = np.nan
    df["GHI_lag1"] = df["GHI"].shift(1)  # baseline persistance
    return df

def xy(df, p):
    if not 1 <= p <= MAX_LAGS:
        raise ValueError(f"p doit être entre 1 et {MAX_LAGS}")
    return df[LAG_COLS[:p]].to_numpy(), df["CSI"].to_numpy()

def reconstruction(csi_pred, df):
    # Recoloration à l'heure CIBLE, puis contraintes du PDF.
    return np.where(df["h"].to_numpy() >= 3,
                    np.maximum(0, np.asarray(csi_pred) + df["GHIcs"].to_numpy()), 0.)

def nrmse(m, f):
    m, f = np.asarray(m), np.asarray(f)
    return 100 * np.sqrt(np.mean((f-m)**2)) / m.mean()

# Tableau de développement : exemple pour p choisi.
dev = make_features(cs_final, DEV_STOP).dropna(subset=LAG_COLS)
X, y = xy(dev, P_EXEMPLE)
display(dev[LAG_COLS[:P_EXEMPLE] + ["CSI"]].head())
print("X :", X.shape, "| y :", y.shape)

# Les jeux de CV sont reconstruits avec le Solis propre à chaque fold.
cv_data = []
for (tr, va), (cs, _) in zip(folds, cs_folds):
    df = make_features(cs, va[-1]+1)
    train = df.iloc[tr].dropna(subset=LAG_COLS)
    valid = df.iloc[va].dropna(subset=LAG_COLS)
    cv_data.append((train, valid))

def grid_search(builder, grid):
    """Grid search chronologique. Score = nRMSE GHI de jour, moyen sur les folds."""
    resultats = []
    # Limite les threads BLAS ; le parallélisme des arbres est réglé par RF_N_JOBS.
    with threadpool_limits(limits=1):
        for k, params in enumerate(ParameterGrid(grid), 1):
            scores = []
            for train, valid in cv_data:
                Xtr, ytr = xy(train, params["p"])
                Xva, _ = xy(valid, params["p"])
                model = builder(params)
                model.fit(Xtr, ytr)
                pred = reconstruction(model.predict(Xva), valid)
                jour = valid["h"].to_numpy() >= 3
                scores.append(nrmse(valid["GHI"].to_numpy()[jour], pred[jour]))
            resultats.append({**params, "configuration": k, "nRMSE CV (%)": np.mean(scores),
                              "std CV (%)": np.std(scores)})
            print(f"Configuration {k}/{len(ParameterGrid(grid))} : nRMSE CV = {np.mean(scores):.3f} %")
    return pd.DataFrame(resultats).sort_values("nRMSE CV (%)").reset_index(drop=True)

# %% [markdown]
# ## 4 — Modèle Random Forest
# Le Random Forest entraîne plusieurs arbres de régression indépendants, généralement sur des échantillons bootstrap de l’apprentissage, en sélectionnant un sous-ensemble aléatoire de variables à chaque séparation. La prévision est la moyenne des prévisions des arbres. On utilise `RandomForestRegressor` de scikit-learn. La cible reste le CSI additif à H+1.
#
# Hyperparamètres à régler dans `RF_MANUEL` ou à explorer dans `RF_GRID` :
# - `p` : nombre de retards du CSI en entrée (au maximum `MAX_LAGS`).
# - `n_estimators` : nombre d’arbres dans la forêt.
# - `max_depth` : profondeur maximale de chaque arbre (`None` = non limitée explicitement).
# - `max_features` : nombre de variables candidates à chaque séparation (`"sqrt"`, `"log2"`, fraction entre 0 et 1, entier ou `None` = toutes les variables). Pour un entier, choisir une valeur qui ne dépasse pas p.
# - `min_samples_split` : nombre minimal d’observations pour diviser un nœud (entier ou fraction).
# - `min_samples_leaf` : nombre minimal d’observations par feuille (entier ou fraction).
# - `max_leaf_nodes` : nombre maximal de feuilles par arbre (`None` = sans limite explicite).
# - `bootstrap` : tirage avec remise des observations d’apprentissage pour chaque arbre.
# - `max_samples` : taille de l’échantillon bootstrap (`None` = taille du train, fraction ou entier) ; doit rester `None` si `bootstrap=False`.
# - `criterion` : critère de séparation (`"squared_error"`, `"friedman_mse"`, `"absolute_error"` ; ce dernier peut être très lent). Ne pas utiliser `"poisson"`, car le CSI peut être négatif.
# - `min_impurity_decrease` : gain d’impureté minimal requis pour une séparation.
# - `ccp_alpha` : intensité de l’élagage des arbres (`0` = pas d’élagage supplémentaire).
# - `random_state` : graine aléatoire pour reproduire les tirages.
# - `min_weight_fraction_leaf` : fraction minimale de poids des observations dans une feuille (0 par défaut).
#
# La grille de départ est volontairement limitée pour garder un temps de calcul raisonnable. `GRID_RF=False` évalue seulement la configuration manuelle sur les mêmes folds. `RF_N_JOBS` règle le nombre de cœurs utilisés pour entraîner les arbres (`-1` = tous les cœurs disponibles ; `1` = séquentiel). Les autres options techniques (`oob_score=False`, `warm_start=False`) restent fixes : la validation est exclusivement temporelle et chaque candidat est entraîné indépendamment. Pas de standardisation nécessaire pour les arbres. Le critère de sélection reste la nRMSE de jour sur le GHI reconstruit.
#
# Attention : ne pas multiplier toutes les listes à la fois. Pour tester plusieurs valeurs de `max_samples` avec et sans bootstrap, faire deux grilles distinctes ou utiliser une liste de dictionnaires dans `RF_GRID` (`ParameterGrid` le permet). Le coût de la forêt peut augmenter fortement avec la profondeur, le nombre d’arbres et le nombre de features.

# %%
GRID_RF = True
RF_N_JOBS = 1  # -1 : tous les cœurs disponibles ; 1 : séquentiel

RF_MANUEL = {
    "p": 6,
    "n_estimators": 60,
    "max_depth": 10,
    "max_features": "sqrt",
    "min_samples_split": 2,
    "min_samples_leaf": 10,
    "max_leaf_nodes": None,
    "bootstrap": True,
    "max_samples": None,
    "criterion": "squared_error",
    "min_impurity_decrease": 0.,
    "ccp_alpha": 0.,
    "random_state": 1,
    "min_weight_fraction_leaf": 0.
}

# Paramètres sur lesquels on peut jouer dans la recherche par grille.
RF_GRID = {
    "p": [6, 24, 70],
    "n_estimators": [30, 60],       # ex. [50, 100, 200]
    "max_depth": [10],              # ex. [5, 10, 15, None]
    "max_features": ["sqrt"],       # ex. ["sqrt", "log2", 0.5, 1.0]
    "min_samples_leaf": [10],       # ex. [1, 5, 10, 20]
    "max_leaf_nodes": [None],       # ex. [31, 63, None]
    "bootstrap": [True],            # ex. [True, False]
    "max_samples": [None],         # ex. [0.5, 0.8, None] si bootstrap=True
    "criterion": ["squared_error"], # ex. ["squared_error", "friedman_mse"]
    "random_state": [1],            # ex. [1, 2, 3]
}

def build_rf(params):
    # p sert à sélectionner les colonnes, pas à configurer scikit-learn.
    rf_params = {k: v for k, v in params.items() if k != "p"}
    return RandomForestRegressor(**rf_params, n_jobs=RF_N_JOBS,
                                 oob_score=False, warm_start=False)

rf_grid = RF_GRID if GRID_RF else {k: [v] for k,v in RF_MANUEL.items()}
nb_config = len(ParameterGrid(rf_grid))
print(f"{nb_config} configurations × {len(cv_data)} folds = {nb_config*len(cv_data)} entraînements")
t0 = perf_counter()
res_rf = grid_search(build_rf, rf_grid)

# Récupération du dictionnaire original : préserve None, bool, entiers et fractions.
ligne = res_rf.iloc[0]
best_rf = list(ParameterGrid(rf_grid))[int(ligne["configuration"]) - 1]
display(res_rf.head(10))
print("RF retenu :", best_rf, "| durée recherche (s) :", round(perf_counter()-t0, 2))

modele_retenu = "RF"  # hyperparamètres sélectionnés sur CV, avant le test


# %% [markdown]
# ## 5 — Test final : prédictions et erreurs sur le GHI
# Une fois les réglages choisis, réapprentissage sur tout le développement (sans les heures du GAP). Les prévisions sont faites à H+1 avec les vraies mesures disponibles jusqu'à H, et non de manière récursive sur toute l'année. On ajoute le ciel clair à la prévision CSI **avant** les métriques et on applique les deux règles (nuit h<3°, non-négativité). Le modèle choisi ne change pas selon le test.
#
# Le tableau compare le modèle sélectionné et les trois baselines sur le jour puis sur toutes les heures. nRMSE, nMAE, nMBE en % de la moyenne des mesures évaluées ; NICEΣ et SS sans unité. Le temps affiché est celui du fit/prédiction ML, hors Solis et feature engineering.

# %%
# Ne lancer cette cellule que lorsque les hyperparamètres sont figés.
full = make_features(cs_final, TEST_STOP)
test = full.iloc[TEST_START:TEST_STOP].dropna(subset=LAG_COLS)
assert len(test) == HEURES_AN, "Des cibles de test ont été écartées."
mes = test["GHI"].to_numpy()
jour = test["h"].to_numpy() >= 3

def contraintes(f):
    return np.where(jour, np.maximum(0, f), 0.)

predictions = pd.DataFrame({
    "Mesure": mes,
    "P": contraintes(test["GHI_lag1"].to_numpy()),
    "CS": contraintes(test["GHIcs"].to_numpy()),
    "SP": reconstruction(test["CSI_lag1"].to_numpy(), test)
}, index=test.index)
modeles = {}
for nom, builder, params in [("RF", build_rf, best_rf)]:
    Xtr, ytr = xy(dev, params["p"])
    Xte, _ = xy(test, params["p"])
    with threadpool_limits(limits=1):
        t0 = perf_counter()
        modeles[nom] = builder(params).fit(Xtr, ytr)
        t_fit = perf_counter() - t0
        t0 = perf_counter()
        predictions[nom] = reconstruction(modeles[nom].predict(Xte), test)
        t_pred = perf_counter() - t0
    print(f"{nom} : fit {t_fit:.3f} s | prévision {len(test)} heures : {t_pred:.3f} s")

def metriques(m, f, fp, fsp):
    e = f - m
    rmse = lambda a: np.sqrt(np.mean((a-m)**2))
    nice = np.mean([(np.mean(np.abs(e)**k) / np.mean(np.abs(fp-m)**k))**(1/k)
                    for k in (1, 2, 3)])
    return {"nMBE (%)": 100*e.mean()/m.mean(),
            "nMAE (%)": 100*np.abs(e).mean()/m.mean(),
            "nRMSE (%)": nrmse(m, f), "R²": r2_score(m,f),
            "NICEΣ": nice, "SS": 1-rmse(f)/rmse(fsp),
            "RMSE (Wh/m²)": rmse(f)}

def tableau_erreurs(mask):
    m = predictions["Mesure"].to_numpy()[mask]
    fp = predictions["P"].to_numpy()[mask]
    fsp = predictions["SP"].to_numpy()[mask]
    return pd.DataFrame({nom: metriques(m, predictions[nom].to_numpy()[mask], fp, fsp)
                         for nom in ["P", "CS", "SP", "RF"]}).T

scores_jour = tableau_erreurs(jour)
scores_total = tableau_erreurs(np.ones(len(test), dtype=bool))
print("Test 2007 — heures de jour")
display(scores_jour.round(3))
print("Test 2007 — toutes les heures")
display(scores_total.round(3))
print("Modèle ML retenu (choisi sur CV) :", modele_retenu)


# %% [markdown]
# ## 6 — Visualisation du GHI réel et prédit
# Changer la date, la durée ou le modèle. Une même abscisse représente la même heure cible pour la mesure (bleu) et la prévision émise une heure avant (rouge). L'axe est horodaté en fin d'heure ; il n'y a pas de décalage graphique artificiel.

# %%
DEBUT = "2007-11-01"  # début de l'intervalle de consommation/mesure
NB_JOURS = 20
MODELE_A_TRACER = modele_retenu  # ou "RF", "SP", "P", "CS"
start = pd.Timestamp(DEBUT)
end = start + pd.Timedelta(days=NB_JOURS)
extrait = predictions.loc[(predictions.index > start) & (predictions.index <= end)]
if extrait.empty:
    raise ValueError("Choisir une période dans le test 2007.")
fig, ax = plt.subplots(figsize=(13, 4))
ax.plot(extrait.index, extrait["Mesure"], color="blue", label="GHI mesuré", lw=1.6)
ax.plot(extrait.index, extrait[MODELE_A_TRACER], color="red", label=f"GHI prédit — {MODELE_A_TRACER}", lw=1.5)
ax.set(title=f"Prévision à H+1 — {MODELE_A_TRACER}", xlabel="Fin de l'heure cible",
       ylabel="GHI (Wh/m²)")
ax.grid(alpha=.25)
ax.legend()
fig.autofmt_xdate()
plt.tight_layout()
plt.show()

