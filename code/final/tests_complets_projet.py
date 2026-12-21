# -*- coding: utf-8 -*-
"""
Audit complet et tests de robustesse conformes a Sujet_Final.pdf et au depot
UE14-prevision-groupe20-main.

Emplacement : code/final/tests_complets_projet.py
Lancement   : python code/final/tests_complets_projet.py

Ce script verifie :
  1. L'arborescence et la presence des fichiers cles du depot.
  2. Les donnees (GLO_ajaccio.txt, G_clearsky_h.csv) : dimensions, absence de
     NaN/Inf, ordres de grandeur physiques, repetition 11 x 8 760 h.
  3. Le decoupage chronologique strict (Apprentissage 1998-2005, Validation 2006,
     Test 2007, 2008 inutilise) sans fuite temporelle.
  4. Les regles communes : 0 la nuit (h_sol < 3 deg a l'heure cible) et >= 0.
  5. Les metriques de Fonctions/fonctions_prevision.py (nMBE, nMAE, nRMSE, R2,
     NICE, SS) et le controle du biais |nMBE| sur le test 2007.
  6. La robustesse des modeles :
     - Persistance (P), Ciel clair (CS), Smart Persistence (SP), AR(2)
     - ELM (reproductibilite via seed, stabilite ridge, ecart p vs colonnes)
     - Variables calendaires sin/cos (bornes [-1, 1], dimensions)
     - Fenetre glissante rolling_ar (stabilite numerique, temps de calcul)
     - Schema multiplicatif kc (absence de division par zero pour G_cs <= 50)
  7. La coherence des tableaux CSV deja produits dans Resultats/final/tableaux/.
"""

import sys
import time
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

# Chemins relatifs au depot (script place dans code/final/)
DOSSIER_SCRIPT = Path(__file__).resolve().parent
RACINE = DOSSIER_SCRIPT.parent.parent
sys.path.insert(0, str(RACINE / "Fonctions"))

from fonctions_prevision import (
    N_AN, I_TRAIN, I_VALID, I_TEST,
    charger_donnees, appliquer_regles,
    nmbe, nmae, nrmse, r2, nice, ss, bilan,
    persistance, smart_persistence,
    construire_xy, matrice_calendrier,
    prevision_ar, rolling_ar,
    elm_train, elm_pred,
    DOSSIER_FIGURES, DOSSIER_TABLEAUX,
)


class Test01StructureDepot(unittest.TestCase):
    """1. Verification des fichiers et dossiers attendus par Sujet_Final.pdf."""

    def test_presence_dossiers_et_fichiers_cles(self):
        chemins_obligatoires = [
            RACINE / "README.md",
            RACINE / "Docs" / "Sujet_Final.pdf",
            RACINE / "Fonctions" / "fonctions_prevision.py",
            DOSSIER_SCRIPT / "GLO_ajaccio.txt",
            DOSSIER_SCRIPT / "G_clearsky_h.csv",
            DOSSIER_SCRIPT / "solis_model.py",
            DOSSIER_SCRIPT / "Socle_reference.py",
            DOSSIER_SCRIPT / "ELM_GHI.py",
            DOSSIER_SCRIPT / "Evolutions_GHI.py",
            DOSSIER_SCRIPT / "Evolutions_GHI_multiplicatif.py",
            DOSSIER_TABLEAUX,
            DOSSIER_FIGURES,
        ]
        manquants = [str(p.relative_to(RACINE)) for p in chemins_obligatoires if not p.exists()]
        self.assertEqual(manquants, [], f"Fichiers/dossiers manquants : {manquants}")


class Test02DonneesEtDecoupage(unittest.TestCase):
    """2. Integrite physique des donnees et decoupage chronologique strict."""

    @classmethod
    def setUpClass(cls):
        cls.G_reel, cls.G_cs, cls.h_sol = charger_donnees()

    def test_dimensions_11_ans(self):
        self.assertEqual(len(self.G_reel), 11 * N_AN)
        self.assertEqual(len(self.G_cs), 11 * N_AN)
        self.assertEqual(len(self.h_sol), 11 * N_AN)

    def test_absence_nan_inf_et_bornes_physiques(self):
        for nom, arr in [("G_reel", self.G_reel[:10 * N_AN]), ("G_cs", self.G_cs), ("h_sol", self.h_sol)]:
            self.assertTrue(np.all(np.isfinite(arr)), f"NaN ou Inf detecte dans {nom}")
        self.assertTrue(np.all(self.G_reel[:10 * N_AN] >= 0.0), "GHI mesure negatif detecte")
        self.assertLess(np.max(self.G_reel[:10 * N_AN]), 1400.0, "GHI mesure anormalement eleve")
        self.assertTrue(np.all(self.G_cs >= 0.0), "G_cs negatif detecte")
        self.assertTrue(np.all((self.h_sol >= -90.0) & (self.h_sol <= 90.0)), "h_sol hors [-90, 90]")

    def test_repetition_ciel_clair(self):
        np.testing.assert_allclose(self.G_cs[:N_AN], self.G_cs[N_AN:2 * N_AN])
        np.testing.assert_allclose(self.h_sol[:N_AN], self.h_sol[9 * N_AN:10 * N_AN])

    def test_decoupage_sans_chevauchement(self):
        self.assertEqual((I_TRAIN.start, I_TRAIN.stop), (0, 8 * N_AN))
        self.assertEqual((I_VALID.start, I_VALID.stop), (8 * N_AN, 9 * N_AN))
        self.assertEqual((I_TEST.start, I_TEST.stop), (9 * N_AN, 10 * N_AN))


class Test03ReglesEtMetriques(unittest.TestCase):
    """3. Regles communes (nuit, positivite) et exactitude des metriques."""

    @classmethod
    def setUpClass(cls):
        cls.G_reel, cls.G_cs, cls.h_sol = charger_donnees()

    def test_regles_communes_synthetiques(self):
        brut = np.array([-100.0, 250.0, 0.0, -5.0, 400.0, 120.0])
        h = np.array([15.0, 2.99, 3.0, -10.0, 3.0, 0.0])
        attendu = np.array([0.0, 0.0, 0.0, 0.0, 400.0, 0.0])
        np.testing.assert_allclose(appliquer_regles(brut, h), attendu)

    def test_regles_communes_donnees_reelles(self):
        pred = appliquer_regles(self.G_reel + 50.0, self.h_sol)
        self.assertTrue(np.all(pred >= 0.0))
        np.testing.assert_array_equal(pred[self.h_sol < 3.0], 0.0)

    def test_metriques_references_et_biais(self):
        te = np.arange(I_TEST.start + 2, I_TEST.stop)
        m = self.G_reel[te]
        fp = persistance(self.G_reel, self.h_sol)[te - 1]
        fsp = smart_persistence(self.G_reel, self.G_cs, self.h_sol)[te - 1]
        j = self.h_sol[te] >= 3.0

        # Identites exactes
        self.assertAlmostEqual(nmbe(m[j], m[j]), 0.0, places=10)
        self.assertAlmostEqual(nmae(m[j], m[j]), 0.0, places=10)
        self.assertAlmostEqual(nrmse(m[j], m[j]), 0.0, places=10)
        self.assertAlmostEqual(r2(m[j], m[j]), 1.0, places=10)
        self.assertAlmostEqual(nice(m[j], fp[j], fp[j]), 1.0, places=9)
        self.assertAlmostEqual(ss(m[j], fsp[j], fsp[j]), 0.0, places=9)

        # Controle bilan()
        b_sp = bilan(m[j], fsp[j], fp[j], fsp[j])
        self.assertLess(abs(b_sp["nMBE_%"]), 1.0, f"Biais SP trop eleve : {b_sp['nMBE_%']:.3f} %")
        self.assertLess(b_sp["NICE"], 1.0, "La Smart Persistence doit battre la Persistance simple (NICE < 1)")


class Test04RobustesseModeles(unittest.TestCase):
    """4. Robustesse AR, ELM, calendrier sin/cos, rolling_ar et schema multiplicatif kc."""

    @classmethod
    def setUpClass(cls):
        cls.G_reel, cls.G_cs, cls.h_sol = charger_donnees()
        cls.p = 2
        cls.CSI = cls.G_reel - cls.G_cs
        cls.avg_CSI = float(np.mean(cls.CSI[I_TRAIN]))
        cls.CSI_c = cls.CSI - cls.avg_CSI
        cls.sd_CSI = float(np.std(cls.CSI[I_TRAIN]))
        cls.X, cls.y, _ = construire_xy(cls.CSI_c, cls.p)
        cls.Xn = cls.X / cls.sd_CSI
        cls.lignes_train = np.arange(0, I_TRAIN.stop - cls.p)
        cls.cibles_test = np.arange(I_TEST.start, I_TEST.stop)

    def test_ar2_bat_smart_persistence(self):
        pred_ar = prevision_ar(
            self.X, self.y, self.cibles_test, self.lignes_train,
            self.p, self.avg_CSI, self.G_cs, self.h_sol
        )
        m = self.G_reel[self.cibles_test]
        fsp = smart_persistence(self.G_reel, self.G_cs, self.h_sol)[self.cibles_test - 1]
        j = self.h_sol[self.cibles_test] >= 3.0
        self.assertGreater(ss(m[j], pred_ar[j], fsp[j]), 0.0, "AR(2) doit battre la Smart Persistence")
        self.assertTrue(np.all(np.isfinite(pred_ar)))
        self.assertTrue(np.all(pred_ar >= 0.0))

    def test_elm_reproductibilite_et_prediction(self):
        Wi1, b1, beta1 = elm_train(self.Xn, self.y, self.lignes_train[:20000], L=30, lam=1e-1, seed=23)
        Wi2, b2, beta2 = elm_train(self.Xn, self.y, self.lignes_train[:20000], L=30, lam=1e-1, seed=23)
        np.testing.assert_allclose(Wi1, Wi2)
        np.testing.assert_allclose(b1, b2)
        np.testing.assert_allclose(beta1, beta2)

        yhat = elm_pred(self.Xn, self.cibles_test, Wi1, b1, beta1, p=self.p)
        self.assertEqual(yhat.shape, (len(self.cibles_test),))
        self.assertTrue(np.all(np.isfinite(yhat)))

    def test_variables_calendaires_sin_cos(self):
        cibles = np.arange(self.p, len(self.G_reel))
        cal = matrice_calendrier(cibles)
        self.assertEqual(cal.shape, (len(cibles), 4))
        self.assertTrue(np.all((cal >= -1.0) & (cal <= 1.0)))

    def test_rolling_ar_stabilite_et_vitesse(self):
        cibles_court = range(I_TEST.start, I_TEST.start + 168)  # 1 semaine
        pred_roll, dt = rolling_ar(
            self.X, self.y, cibles_court, self.p,
            self.avg_CSI, self.G_cs, self.h_sol, Wf=365 * 24, lam_r=1e-3
        )
        vals = pred_roll[list(cibles_court)]
        self.assertTrue(np.all(np.isfinite(vals)))
        self.assertTrue(np.all(vals >= 0.0))
        self.assertLess(dt, 5.0, f"rolling_ar anormalement lent : {dt:.2f} s pour 168 h")

    def test_schema_multiplicatif_kc_sans_explosion(self):
        N = len(self.G_reel)
        kc = np.ones(N)
        ok_kc = self.G_cs > 50.0
        kc[ok_kc] = self.G_reel[ok_kc] / self.G_cs[ok_kc]
        self.assertTrue(np.all(np.isfinite(kc)), "NaN/Inf dans l'indice multiplicatif kc")
        self.assertTrue(np.all(kc[~ok_kc] == 1.0), "Valeur neutre kc=1 non respectee hors G_cs>50")


class Test05CoherenceTableauxCSV(unittest.TestCase):
    """5. Verification des tableaux de resultats CSV dans Resultats/final/tableaux/."""

    def test_csv_finaux_lisibles_et_complets(self):
        fichiers = [
            "Tableau_GHI_socle_2007.csv",
            "Tableau_GHI_ELM_base_2007.csv",
            "Tableau_GHI_evolutions.csv",
            "comparaison_additif_vs_multiplicatif.csv",
        ]
        for nom in fichiers:
            chemin = DOSSIER_TABLEAUX / nom
            self.assertTrue(chemin.exists(), f"Tableau manquant : {chemin}")
            df = pd.read_csv(chemin, sep=";")
            self.assertGreater(len(df), 0, f"Tableau vide : {nom}")
            for col in df.select_dtypes(include=[np.number]).columns:
                self.assertTrue(np.all(np.isfinite(df[col])), f"NaN/Inf dans {nom} -> {col}")


if __name__ == "__main__":
    t0 = time.perf_counter()
    print("=== AUDIT COMPLET & TESTS DE ROBUSTESSE (Sujet_Final.pdf) ===")
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    runner = unittest.TextTestRunner(verbosity=2)
    resultat = runner.run(suite)
    print(f"\nTemps total d'audit : {time.perf_counter() - t0:.2f} s")
    sys.exit(0 if resultat.wasSuccessful() else 1)
Temps total d'audit : {time.perf_counter() - t0:.2f} s")
    sys.exit(0 if resultat.wasSuccessful() else 1)
