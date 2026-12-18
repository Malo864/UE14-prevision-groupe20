# UE14-prevision-groupe20
Dans ce mini-projet, on se proposera de prévoir différentes grandeurs à partir de séries temporelles dans divers domaines(qualité de l'air, trafic routier, économie...). On comparera alors les différents résultats selon les méthodes utilisées (AR, ELM, persistance, avec ou sans différenciation).

Ce travail sera réalisé par notre groupe constitué de 6 membres :
Bahr Chahine, Alfred Marchon, Tom Vicq, Dylan Gueddoudj, Tarik Mesbahi, Malo Belhomme (responsable)

ARCHITECTURE :

Le dossier 'rapports' comporte une bibliographie 'état de l'art' de chaque membre du groupe sur la prédiction de GHI.
Le dossier 'Data' comporte les séries temporelles utilisées par chaque membre du groupe.
Le dossier 'Fonctions' contient les fonctions générales utilisées par tous les membres du groupe, puis 'Code' contient les codes complets de chaque étudiant. 
'Résultats' comporte les courbes finales permettant de comparer l'efficacité des différentes méthodes de prédiction.
Enfin, 'Doc' correspond aux ressources nous ayant permis l'élaboration du code.



LISTE DES SÉRIES :

Malo : pollution dans l'air en PM10, données de geodair (https://www.geodair.fr/donnees/consultation) Open License

Tom : Comptage de vélos, https://opendata.paris.fr/explore/dataset/comptage-velo-historique-donnees-compteurs/information/, Open Database License (ODbL) 1.0.

Dylan : température de l'air à Paris, Open-Météo Historical Weather API, CC BY 4.0 (Creative Commons Attribution 4.0 International) 

Alfred : prix du bitcoin en USDT, data.binance.vision, CC BY-NC-SA 4.0

Bahr : Consommation énergétique en MW en moyenne par foyer français (données d'historique énergie) , OPENDATA RÉSEAUX-ÉNERGIES, données éCO2mix nationales (RTE - Réseau de Transport d'Électricité), Licence Ouverte v2.0 Etalab

Tarik : concentration horaire de NO2 dans l'air, station Ajaccio Canetto, données de geodair (https://www.geodair.fr/donnees/consultation), Licence Ouverte v2.0


LOGICIELS/VERSIONS : 
Tous les codes ont été écrites sous Python, avec les versions suivantes :

Alfred : 3.14.7

Malo : 3.12

Dylan : 3.14.7

Tom : 3.12

Bahr : 3.14.7

Tarik : 3.15.3

LICENSE DU TRAVAIL :

License MIT

=====================================================================
PROJET FINAL (sujet final UE14) : prévision à 1 h du GHI à Ajaccio
=====================================================================

Pour le mini-projet final, le groupe travaille sur la prévision du rayonnement
solaire global horizontal (GHI) à Ajaccio (fichier fourni GLO_ajaccio.txt,
1998-2008, 96 360 heures) pour l'EMS d'un smart district, avec le protocole
du sujet : apprentissage 1998-2005, validation 2006, test 2007 (mesuré une
seule fois), 2008 inutilisé.

Organisation (même esprit que le travail intermédiaire n°2) :
- code/final/ : codes du projet final
  - solis_model.py : étape 1, modèle de ciel clair Solis (zone 2 maritime retenue,
    w = 0,08 cm, aod = 0,75 optimisés sur 2005) -> G_clearsky_h.csv/.npz
  - Socle_reference.py : étape 2, socle P / CS / SP / AR(2) sur le CSI
  - ELM_GHI.py : étape 3, ELM de base (L=50, lambda=0, seed 1)
  - Evolutions_GHI.py : étape 4, évolutions (6.1 ELM optimisé obligatoire,
    6.3 différenciation, 6.4 sin/cos, 6.5 GHI brut, 6.6 fenêtre glissante)
  - données : GLO_ajaccio.txt (Météo-France, J/cm²) et le ciel clair final
- Fonctions/fonctions_prevision.py : fonctions communes réutilisées par tous
  les scripts (métriques nMBE/nMAE/nRMSE/R2/NICE/SS, règles, AR, ELM, rolling)
- Resultats/final/ : figures (figures/) et tableaux (tableaux/) du projet final
- rapports/final/ : rapport final à rendre (12-15 pages hors annexes)

Lancement : python code/final/solis_model.py, puis Socle_reference.py,
ELM_GHI.py, Evolutions_GHI.py (Python 3, voir requirements.txt).

Résultats clés (test 2007, heures de jour h >= 3°) :
- smart persistence : nRMSE 21,3 % ; AR(2) : 20,5 % (SS = +0,04)
- ELM base : 19,7 % ; ELM optimisé (6.1, L=100, lambda=0,1) : 19,6 % (SS = +0,08,
  modèle recommandé) ; ELM + sin/cos (6.4) : 19,5 %
- chiffres après correction de la lecture du fichier de mesures (header=None) :
  les anciennes valeurs (SP 24,1 %, ELM + sin/cos 19,3 %...) étaient décalées d'une heure

Qui a fait quoi : tout le code GHI final a été écrit et relu collectivement par
le groupe (contribution de chacun visible dans l'onglet Insights -> Contributors
du dépôt) ; les rôles inter 2 (séries perso) restent dans code/<prenom>/.











