# Prévision du GHI à H+1 à Ajaccio — méthodes complémentaires

**Usage IA, contributeurs**

Le modèle Claude a été utilisé pour la création du code et la rédaction de ce ReadMe.

Travail de ce dossier réalisé par : Alfred Marchon

**Vérification**

Vérifications par : Tom Vicq

Méthodes utilisées : Les scripts et notebooks annexes de ce dossier (`modeleAR_annexe.py`, `modeleELM_annexe.py`, `modeleGB_annexe.py`, `modeleRF_annexe.py`) sont contrôlés par extraction AST de la classe `ELM` et des utilitaires associés (`nrmse`, `reconstruction`, `contraintes`) sur des jeux `(X, y)` synthétiques. Le protocole couvre la **reproductibilité** (`fit`/`predict` à graine fixée), le comportement sur **zéros en entrée** (sortie finie et cohérente), la robustesse aux **données bruitées** (hausse du `nrmse` lorsque $\sigma$ augmente), les **tests de stress** (propagation de `NaN` sans masquage amont et tenue sur valeurs extrêmes) et la **dérive** (dégradation mesurée entre jeu de référence et jeu décalé en variance/moyenne).

Approbateur : Dylan Gueddoudj

**Mines Paris – PSL | UE14 « Terre et société » | Groupe 20**

Ce dossier présente une contribution complémentaire au travail dans following_instructions de prévision horaire du rayonnement solaire global horizontal (GHI). Notre objectif est de comparer quatre familles de modèles — AR, ELM, Gradient Boosting et Random Forest — à l'aide d'un protocole d'apprentissage et d'évaluation commun, reproductible et configurable.


## 1. Fichiers et exécution

| Fichier | Contenu |
|---|---|
| `modeleAR_annexe.ipynb` / `.py` | Autorégression linéaire et Ridge |
| `modeleELM_annexe.ipynb` / `.py` | Extreme Learning Machine : largeur, activation, régularisation et initialisation configurables |
| `modeleGB_annexe.ipynb` / `.py` | Gradient Boosting à histogrammes |
| `modeleRF_annexe.ipynb` / `.py` | Random Forest |

Chaque notebook comporte six blocs : lecture et découpage, modèle Solis, construction des entrées, modélisation et recherche d'hyperparamètres, évaluation finale, visualisation.

Les dépendances sont `numpy`, `pandas`, `matplotlib`, `scipy`, `scikit-learn`, `threadpoolctl` et `ipython`. Les scripts utilisent `Path("GLO_ajaccio.txt")` 

Les réglages principaux se trouvent dans les blocs 1, 3, 4 et 6 : `GAP`, `N_SPLITS`, `MAX_LAGS`, `GRID_AR` / `GRID_ELM` / `GRID_GB` / `GRID_RF`, les dictionnaires `*_GRID` et `*_MANUEL`, ainsi que `DEBUT`, `NB_JOURS` et `MODELE_A_TRACER`. Le mode manuel évalue lui aussi la configuration imposée sur les folds avant le test. Le bloc 5 doit être exécuté une fois les choix figés.

## 2. Socle physique et règles conservées

Nous utilisons les données horaires d'Ajaccio de 1998 à 2008 (8 760 observations par an, sans 29 février). Le rayonnement mesuré, fourni en J/cm², est converti en Wh/m² en le divisant par 0,36. Les dates correspondent à la **fin de l'heure mesurée**.

Comme dans le sujet et dans les scripts du groupe, le modèle Solis représente la composante déterministe du rayonnement. Les modèles statistiques apprennent l'indice de ciel clair additif :

$$CSI_t = GHI_t - GHI_{cs,t}.$$

Pour prévoir l'heure cible $t$, les entrées sont les $p$ dernières observations du CSI, de $t-1$ à $t-p$. Après prédiction du CSI, le GHI est reconstruit avec le ciel clair de l'heure **cible** :

$$\widehat{GHI}_t = \begin{cases}0 & h_t < 3^\circ,\\ \max(0,\widehat{CSI}_t + GHI_{cs,t}) & h_t \geq 3^\circ.\end{cases}$$

Les références restent la persistance (P), le ciel clair (CS) et la smart persistence (SP). Les mêmes règles physiques sont appliquées aux références et aux quatre modèles. Les prévisions sont à un pas : à chaque heure, les mesures passées sont supposées disponibles, y compris les mesures déjà acquises pendant le test. Il ne s'agit pas d'une prévision récursive de toute l'année à partir d'une seule observation initiale.

## 3. Évolution principale : validation croisée chronologique

Le sujet impose initialement un apprentissage en 1998–2005, une validation en 2006 et un test en 2007. Nous proposons de réunir l'apprentissage et la validation dans un ensemble de développement couvrant 1998–2006, afin d'évaluer les hyperparamètres sur plusieurs années successives plutôt que sur la seule année 2006.

La méthode repose sur `TimeSeriesSplit` avec trois folds, une fenêtre d'apprentissage croissante, des validations de 8 760 heures et un intervalle de séparation de 72 heures (`GAP`).

| Fold | Fin de l'apprentissage | Début de la validation | Fin de la validation |
|---|---|---|---|
| 1 | 26/12/2003 00 h | 29/12/2003 01 h | 29/12/2004 00 h |
| 2 | 26/12/2004 00 h | 29/12/2004 01 h | 29/12/2005 00 h |
| 3 | 26/12/2005 00 h | 29/12/2005 01 h | 29/12/2006 00 h |

Le GAP évite le recouvrement des fenêtres de données d'apprentissage et de validation pour des ordres inférieurs ou égaux à 72. Il n'interdit pas d'utiliser les mesures effectivement connues avant l'heure cible pour réaliser une prévision à H+1.

Pour chaque configuration, nous entraînons un nouveau modèle sur chacun des folds. Le critère de sélection est la moyenne des trois nRMSE calculées sur le GHI reconstruit, aux heures de jour. Nous conservons également l'écart-type des trois scores, qui renseigne sur la stabilité temporelle (sans constituer un intervalle de confiance).

Après sélection, le modèle est réentraîné sur l'ensemble de développement (78 768 observations avant construction des retards, soit les neuf années moins les 72 dernières heures). Le test correspond exactement aux 8 760 heures de 2007, du 01/01/2007 à 01 h au 01/01/2008 à 00 h. L'année 2008 n'intervient ni dans le calibrage, ni dans l'apprentissage, ni dans la sélection des hyperparamètres.

**Intérêt :** réduire la dépendance des réglages à une année de validation particulière et exploiter davantage de données pour l'apprentissage final. 

## 4. Calibrage de Solis : optimisation et prévention des fuites temporelles

Le sujet propose de sélectionner la meilleure zone sur 2005, puis de rechercher successivement `w` (vapeur d'eau précipitable) et `aod` (épaisseur optique des aérosols), en envisageant aussi une optimisation conjointe par Nelder–Mead.

Le script collectif `solis_model.py` met déjà en œuvre les deux ordres de recherche séquentielle et une optimisation conjointe par Nelder–Mead à sept initialisations.

Dans nos annexes, nous utilisons la méthode de Powell : une méthode sans gradient qui effectue des minimisations successives selon des directions qu'elle adapte. La fonction de coût reste la nMAE entre GHI mesuré et GHI ciel clair, sur toutes les heures d'apprentissage. La meilleure zone est sélectionnée aux paramètres initiaux `w = 0.5`, `aod = 0.15`, puis les deux paramètres continus sont optimisés conjointement avec les bornes du sujet : `w` entre 0,01 et 10 cm ; `aod` entre 0,01 et 1.

Le changement essentiel concerne la période de calibrage :

- un Solis indépendant est ajusté exclusivement sur l'apprentissage de chaque fold (pour éviter une fuite de données)
- le Solis final est ajusté sur l'ensemble de développement, avant le test ;
- le CSI et les retards sont reconstruits avec le Solis correspondant

Les paramètres obtenus dans les quatre annexes sont identiques, car leur bloc Solis est identique :

| Calibrage | Zone | w (cm) | aod | nMAE (%) |
|---|---|---:|---:|---:|
| Fold 1 | Maritime | 4,259140 | 0,157145 | 22,052 |
| Fold 2 | Maritime | 4,412129 | 0,157951 | 22,624 |
| Fold 3 | Maritime | 4,315954 | 0,159203 | 22,591 |
| Final | Maritime | 4,345769 | 0,158209 | 22,592 |

Les paramètres restent proches entre les folds, mais cela ne garantit pas leur identifiabilité physique. Powell n'est pas nécessairement supérieur à Nelder–Mead mais juste une méthode différente de minimisation de l'erreur. 


## 5. Construction des entrées et choix des modèles

Les retards du CSI sont construits avec `pandas.shift`, de 1 à `MAX_LAGS` (72 par défaut). Le même ensemble de lignes valides est utilisé pour tous les ordres testés. Les fenêtres qui traversent une interruption temporelle, notamment le 29 février absent, sont écartées. Des assertions vérifient la taille de la série, l'ordre des dates et le nombre de cibles de test.

Contrairement au centrage explicite du CSI dans les scripts following_instructions, nos modèles AR et ELM apprennent directement le CSI et standardisent chaque colonne d'entrée à partir du train courant (`StandardScaler`). Les modèles à arbres ne nécessitent pas cette standardisation. Dans les quatre cas, la cible reste le CSI non centré.

| Modèle | Apport par rapport aux scripts collectifs | Configuration retenue sur la CV |
|---|---|---|
| AR / Ridge | Ordre et régularisation sélectionnés conjointement ; régression scikit-learn sans inversion matricielle explicite | `p=70`, `alpha=100` |
| ELM | Recherche conjointe de l'ordre, du nombre de neurones, de l'activation (tanh, ReLU, sigmoïde), de la Ridge et de la graine | `p=6`, `L=100`, `relu`, `alpha=10`, `seed=1` |
| Gradient Boosting | Modèle non linéaire supplémentaire ; arbres construits successivement pour corriger les erreurs ; histogrammes pour accélérer les séparations | `p=70`, 100 itérations, taux 0,05, 15 feuilles maximum, 20 échantillons minimum par feuille |
| Random Forest | Modèle non linéaire supplémentaire ; moyenne d'arbres entraînés sur des échantillons bootstrap du train, avec sous-ensemble aléatoire de variables aux séparations | `p=6`, 60 arbres, profondeur 10, `max_features="sqrt"`, 10 échantillons minimum par feuille |

Le bloc ELM conserve le principe frugal d'une couche cachée aléatoire figée et d'une régression de sortie seule entraînée. Le code dans following_instructions explore déjà la largeur, la Ridge et 50 initialisations ; sa sélection est toutefois organisée en étapes, avec une moyenne sur trois graines par case de la grille initiale, puis une sélection de graine sur validation. Notre grille explore toutes les combinaisons prévues, mais seulement quatre graines dans la version fournie. Elle ne remplace donc pas une étude approfondie de la variabilité des initialisations et ne satisfait pas à elle seule le protocole des 50 candidats demandé en 6.1.
 

## 6. Résultats des annexes

Les valeurs ci-dessous proviennent des sorties enregistrées dans les quatre notebooks. Les métriques de test sont calculées sur 2007, avec la moyenne des mesures correspondant au masque évalué. Le NICEΣ compare les normes d'erreur à la persistance ; le SS compare la RMSE à la smart persistence. Plus la nRMSE et le NICEΣ sont faibles, mieux c'est ; un SS positif indique un gain par rapport à SP.

| Modèle | nRMSE CV (%) | Écart-type CV (points) | nRMSE jour (%) | nRMSE toutes heures (%) | nMBE jour (%) | R² jour | NICEΣ jour | SS jour |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| P | — | — | 35,216 | 51,063 | -1,418 | 0,751 | 1,000 | -0,656 |
| CS | — | — | 37,113 | 53,809 | 12,579 | 0,724 | 1,028 | -0,745 |
| SP | — | — | 21,264 | 30,898 | 1,264 | 0,909 | 0,594 | 0,000 |
| AR | 20,179 | 1,036 | 20,248 | 29,432 | 1,048 | 0,918 | 0,570 | 0,048 |
| ELM | 19,715 | 1,048 | 19,719 | 28,668 | 1,218 | 0,922 | 0,555 | 0,073 |
| GB | **19,199** | 0,874 | **19,217** | **27,944** | 0,599 | 0,926 | 0,542 | 0,096 |
| RF | 19,523 | 0,991 | 19,263 | 28,010 | 0,852 | 0,926 | 0,543 | 0,094 |

Les quatre modèles améliorent la smart persistence sur le test. Le Gradient Boosting obtient la meilleure nRMSE moyenne en validation croisée parmi les configurations explorées, ainsi que la plus faible nRMSE de jour sur le test. Son gain face à SP est de 2,047 points de nRMSE, soit environ 9,6 % de réduction relative de la RMSE. Le Random Forest offre une précision très proche, avec seulement six retards.

Le contrôle du biais signale les modèles AR et ELM (`|nMBE| > 1 %` de jour). Les règles de reconstruction, le seuil nocturne et le centrage peuvent contribuer au biais, mais une décomposition des erreurs serait nécessaire pour en établir la cause exacte. GB et RF restent sous ce seuil.


## 7. Synthèse des différences avec le travail following_instructions

| Aspect | following_instructions | new_methods |
|---|---|---|
| Validation | Année 2006 unique | Trois validations chronologiques, fenêtre croissante |
| Entraînement final | 1998–2005 | 1998–2006, hors GAP |
| Test | 2007 | 2007, inchangé |
| Solis | Calibrage 2005 ; séquentiel et Nelder–Mead multi-départ | Powell borné ; calibrage par fold et final |
| AR | PACF, validation de plusieurs ordres et AR(2) retenu | Ordre et Ridge optimisés ensemble sur la nRMSE de jour |
| ELM | ELM de base, puis grille largeur/Ridge et 50 graines | Ordre, largeur, activation, Ridge, graine dans une grille commune |
| Nouveaux modèles | Variantes ELM et AR | Gradient Boosting et Random Forest |
| Autres évolutions | Différenciation, variables calendaires, GHI brut, fenêtre glissante ; analyses mensuelles | Non reprises dans les quatre annexes |


**Conclusion.** new_methods porte principalement sur la validation temporelle, le calibrage intégré de Solis sans fuite entre folds, la sélection conjointe des hyperparamètres et l'élargissement de la comparaison à deux modèles à arbres. Le Gradient Boosting et le Random Forest améliorent la précision dans les essais présentés, mais la simplicité et le coût de l'AR et de l'ELM demeurent des arguments importants dans le cadre d'une prévision frugale.


