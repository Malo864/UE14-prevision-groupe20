from pathlib import Path
import ast
import numpy as np

DOSSIER = Path(__file__).resolve().parent


def _extraire_fonctions(fichier: str, noms: list[str]) -> dict:
    src = (DOSSIER / fichier).read_text(encoding="utf-8", errors="replace")
    tree = ast.parse(src)
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in noms]
    mod = ast.Module(body=nodes, type_ignores=[])
    ns = {"np": np}
    exec(compile(mod, fichier, "exec"), ns)
    return ns


def _serie_solaire(n: int = 480, seed: int = 0):
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float)
    cs = np.maximum(0.0, 850.0 * np.sin(np.pi * (t % 24) / 24.0))
    y = np.maximum(0.0, cs * (0.85 + 0.04 * rng.standard_normal(n)))
    h_sol = 60.0 * np.sin(np.pi * (t % 24) / 24.0)
    return y, cs, h_sol


def test_reproductibilite():
    m = _extraire_fonctions("first_models_GHI.py", ["persistance", "SP", "prevision_ar", "nrmse"])
    y, cs, h_sol = _serie_solaire(360, seed=1)
    p1 = m["persistance"](y, h_sol)
    p2 = m["persistance"](y, h_sol)
    sp1 = m["SP"](y, cs, h_sol)
    sp2 = m["SP"](y, cs, h_sol)
    ar1 = m["prevision_ar"](y[:240], y[240:], cs[240:], p=2, avg=1, rules="clip", h_sol_to_pred=h_sol[240:])
    ar2 = m["prevision_ar"](y[:240], y[240:], cs[240:], p=2, avg=1, rules="clip", h_sol_to_pred=h_sol[240:])
    assert np.array_equal(p1, p2)
    assert np.allclose(sp1, sp2, atol=1e-12)
    assert np.allclose(ar1, ar2, atol=1e-12)


def test_zeros_en_entree():
    m = _extraire_fonctions("first_models_GHI.py", ["persistance", "SP", "nmbe", "nmae", "nrmse", "r2"])
    z = np.zeros(120)
    h_sol = np.zeros(120)
    p = m["persistance"](z, h_sol)
    sp = m["SP"](z, z, h_sol)
    assert p.ndim == 1 and len(p) == len(z) - 1 and np.all(np.isfinite(p))
    assert sp.ndim == 1 and len(sp) == len(z) - 1 and np.all(np.isfinite(sp))
    for fn in ("nmbe", "nmae", "nrmse"):
        val = m[fn](z, z)
        assert np.isfinite(val) or np.isnan(val), f"{fn} invalide sur zéros"


def test_donnees_bruitees():
    m = _extraire_fonctions("first_models_GHI.py", ["SP", "nrmse", "nmae"])
    y, cs, _ = _serie_solaire(480, seed=2)
    base_pred = m["SP"](y, cs, h_sol)
    base_rmse = m["nrmse"](y[1:], base_pred[:-1])
    prev_rmse = base_rmse
    for sigma in (10.0, 30.0, 80.0, 150.0):
        rng = np.random.default_rng(int(sigma))
        y_bruit = np.maximum(0.0, y + rng.normal(0.0, sigma, size=y.shape))
        pred_bruit = m["SP"](y_bruit, cs, h_sol)
        rmse_bruit = m["nrmse"](y_bruit[1:], pred_bruit[:-1])
        assert np.isfinite(rmse_bruit)
        assert rmse_bruit >= prev_rmse * 0.95
        prev_rmse = rmse_bruit
    assert prev_rmse > base_rmse * 1.3


def test_stress():
    m = _extraire_fonctions("first_models_GHI.py", ["persistance", "SP", "nrmse"])
    y, cs, h_sol = _serie_solaire(120, seed=3)
    y_nan = y.copy()
    y_nan[20] = np.nan
    p_nan = m["persistance"](y_nan, h_sol)
    assert np.isnan(p_nan[21]), "persistance devrait propager NaN sans masquage silencieux"

    y_inf = y.copy()
    y_inf[40] = np.inf
    sp_inf = m["SP"](y_inf, cs, h_sol)
    assert not np.all(np.isfinite(sp_inf)), "SP devrait signaler/propager inf"

    y_pic = y.copy()
    y_pic[60] = 1e6
    err_pic = m["nrmse"](y_pic[1:], y[:-1])
    assert np.isfinite(err_pic) and err_pic > 100.0


def test_derive():
    m = _extraire_fonctions("first_models_GHI.py", ["SP", "nrmse", "nmbe"])
    y_ref, cs, _ = _serie_solaire(480, seed=4)
    pred_ref = m["SP"](y_ref, cs, h_sol)
    rmse_ref = m["nrmse"](y_ref[1:], pred_ref[:-1])

    # Dérive d'amplitude (-40%) + biais (+120) sur période récente
    y_drift = np.maximum(0.0, y_ref * 0.6 + 120.0)
    pred_drift = m["SP"](y_drift, cs, h_sol)
    rmse_drift = m["nrmse"](y_drift[1:], pred_drift[:-1])
    mbe_drift = m["nmbe"](y_drift[1:], pred_drift[:-1])
    assert np.isfinite(rmse_drift) and np.isfinite(mbe_drift)
    assert rmse_drift > rmse_ref * 1.15


if __name__ == "__main__":
    for fn in (test_reproductibilite, test_zeros_en_entree, test_donnees_bruitees, test_stress, test_derive):
        fn()
    print("OK : test_suite_following_instructions.py")
