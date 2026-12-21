# Résultats en suivant les consignes du sujet de Mr.Voyant.

Dans ce dossier, les différentes figures et tableaux s'enregistrent automatiquement dans les dossiers Résultats/final/tableaux et Résultats/final/figures. 

**Usage IA, contributeurs**

Usage du modèle de Claude pour le modèle Solis, de Mistral AI pour l'amélioration des premiers modèles et pour l'ELM, et de Gemini pour les tests et le modèle multiplicatif.

Modèle Solis avec tracés associés, GHI clear sky : Bahr Chahine

Premier code pour AR, persistance, SP et calculs d'erreurs : Malo Belhomme

Optimisation de ce code, des tracés, et ajout de l'ELM : Dylan Gueddoudj

Modèle multiplicatif du clear sky : Tom Vicq


**Vérifications**

Vérifications par : Tom Vicq

Méthodes utilisées : La validation de ce dossier cible les briques du socle et de l'ELM (`solis_model.py`, `first_models_GHI.py`, `ELM_GHI.py`, `Evolutions_GHI.py`) par extraction AST des fonctions clés (`persistance`, `SP`, `prevision_ar`, `nmbe`, `nmae`, `nrmse`, `r2`). Les tests vérifient la **reproductibilité** déterministe sur des séries solaires synthétiques (profil journalier en demi-sinusoïde et hauteur solaire), la tenue aux **zéros en entrée**, la sensibilité aux **données bruitées** (balayage de $\sigma$ avec contrôle de la hausse du `nRMSE`), les **tests de stress** (`NaN` propagé par `persistance`, `inf` sur `SP`, pic extrême sur `nrmse` sans pré-nettoyage) ainsi que la **dérive** (changement d'échelle et de biais sur la série évaluée).

Approbateur : Bahr Chahine
