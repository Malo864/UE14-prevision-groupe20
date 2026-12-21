
# Travail final de prédiction à Ajaccio

Ce github rassemble le travail réalisé par le groupe 20 de l'UE14 (qui simule un bureau d'ingénierie) pour prédire le GHI sur le site d'Ajaccio, à H+1. Ce travail a pour but d'étudier les intérêts économiques de la mise en place d'une telle prédiction pour un Energy Management System (EMS) situé à Ajaccio, et notamment si il vaut mieux l'implémenter soi même ou faire appel à des prestataires extérieurs.

Pour ce faire, nous disposions uniquement des données d'ensoleillement sur le site de 1998 à 2008, le but était donc de comparer différentes méthodes de prédiction telles que la persistance, la smart persistance SP, le AR(p) et l'ELM et ainsi de trouver la méthode la plus robuste et facile à mettre en place. Le groupe a de plus pris la liberté d'essayer deux modèles additionnels : le gradient boosting GB et Random Forest RF, dont les résultats seront discutés dans le rapport final. Pour ce faire, on s'est servi du modèle de ciel clair Solis pour concentrer les prédictions sur les variations dues aux phénomènes rapides tels que la présence de nuages, en éliminant les facteurs lents et périodiques tels que l'heure de la journée et la saison.             


Ce dossier "Ajaccio_final" contient tous les codes propres utilisés dans le projet de prédiction du GHI à H+1 à Ajaccio. 

Ce travail a été réalisé de deux manières différente pour vérifier et comparer les résultats. Chacun des 2 dossiers 
"Following_instructions" et "new_methods" constitue donc le code complet permettant l'obtention des résultats avec une des méthode utilisée. 
Chaque dossier est accompagné d'un ReadMe où est indiqué l'usage potentiel de l'IA, les vérificateurs du code et les méthodes utilisées, ainsi que comment utiliser le code présenté et ses effets de bords (dossiers où sont sauvegardés les figures, tableaux...).


# Dossier following_instructions


Ce dossier suit les consignes du sujet proposé par Mr.Voyant. Les différents résultats (tableaux, figures) sont téléchargés automatiquement au lancement du code dans le dossier Resultats/final. 
Le meilleur modèle testé est l'ELM allié à la méthode du sin/cos pour prendre en compte la variation journalière (nRMSE=19.5%). Avec des temps de calcul similaires, les ELM avec divers hyperparamètres restent dominants en terme d'erreur sur les données de test. Le modèle AR avec p=2 arrive juste après, avec une augmentation significative de nRMSE (+1 point) mais qui s'accompagne aussi d'une baisse du temps de calcul et d'apprentissage. Ces modèles sont satisfaisants dans la mesure où ils battent la smart persistance : l'implantation de ces méthodes de calcul n'est pas dénuée d'intérêt. De plus, pour tous ces modèles, l'usage du modèle de ciel clair est très bénéfique (4 points de mieux pour l'ELM, 6 points pour l'AR(2)...) sans coûter plus en calcul, c'est donc un ajout très satisfaisant.






# Dossier new_methods


Dans ce dossier, on s'éloigne légèrement des instructions du sujet : on implémente des données de validation croisées avec celles d'apprentissage, une nouvelle calibration du Solis et deux nouvelles méthodes de prédiction. On observe de même parmi les premiers modèles que l'ELM est le modèle le plus performant devant l'AR. De plus, les deux modèles additionnels testés (GB et RF) sont plus performants de près de 0.5 points, mais bien plus lents à entrainer et prédire. Plus de détails sont disponibles sur le ReadMe de ce dossier.

## Protocole de tests et de validation

Les scripts de `Ajaccio_final/` sont vérifiés via des suites de tests Python (compatibles `pytest` et exécution directe) organisées par sous-dossier (`following_instructions/` et `new_methods/`), en complément de la vérification de `code/final/`. Afin d'éviter l'exécution involontaire des blocs de niveau module ou des chargements lourds (`GLO_ajaccio.txt`), les tests s'appuient sur l'analyse syntaxique (`ast`) pour extraire et isoler les fonctions ou classes cibles. Cinq axes sont systématiquement contrôlés : **reproductibilité** (graines fixes et égalité numérique stricte entre exécutions), **zéros en entrée** (absence de plantage ou de valeurs non finies sur des séries/matrices nulles), **données bruitées** (ajout de bruit gaussien d'amplitude croissante $\sigma$ et suivi de la dégradation de l'erreur), **tests de stress** (injection de `NaN`, `±inf` et pics extrêmes *sans* nettoyage préalable afin d'observer la propagation réelle) et **dérive** (comparaison des métriques d'erreur et de biais entre une référence et une série décalée en amplitude/biais).




# Remarque générale sur les deux travaux

Tout d'abord, on remarque que le modèle de ciel clair optimal séléctionné est très différent entre les deux travaux. En effet, dans le dossier following_instructions, le ciel clair qui est exhibé semble plutôt correspondre à une tendance de l'ensoleillement en fonction de la hauteur solaire, et non pas une limite haute atteinte en l'absence de nuages comme on a dans le dossier new_methods. Cela ne semble néanmoins pas trop impacter les résultats puisque les scores d'erreurs de nRMSE sont espacés de au plus 0.3 points, et l'ordre de performance des modèles reste inchangé. 



# Suivi du travail réalisé par chacun


**Dossier following_instructions :**


Modèle Solis avec tracés associés, GHI clear sky : Bahr Chahine

Premier code pour AR, persistance, SP et calculs d'erreurs : Malo Belhomme

Optimisation de ce code, des tracés, et ajout de l'ELM : Dylan Gueddoudj

Ajout du modèle multiplicatif en comparaison à l'additif pour l'ELM : Tom Vicq

Vérification des codes : Tom Vicq

**Dossier new_methods :**

Entièreté du code, des figures et du ReadMe : Alfred Marchon

Vérification des codes : Tom Vicq

**Rédaction des rapports :**


Rédaction entière du rapport final : Tarik Mesbahi

Gestion du github et premier jet du ReadMe : Malo Belhomme




