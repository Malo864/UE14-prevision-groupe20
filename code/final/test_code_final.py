from pathlib import Path
import ast
import numpy as np

DOSSIER = Path(__file__).resolve().parent


def _extraire_socle():
    src = (DOSSIER / "Socle_reference.py").read_text(encoding="utf-8", errors="replace")
    tree = ast.parse(src)
    noms = ["persistance", "SP", "prevision_ar", "nmbe", "nmae", "nrmse", "r2", "ss"]
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in noms]
    mod = ast.Module(body=nodes, type_ignores=[])
    ns = {"np": np}
    exec(compile(mod, "Socle_reference.py", "exec"), ns)
    return ns


def _serie_ghi(n: int = 480, seed: int = 0):
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float)
    cs = np.maximum(0.0, 900.0 * np.sin(np.pi * (t % 24) / 24.0))
    y = np.maximum(0.0, cs * (0.88 + 0.04 * rng.standard_normal(n)))
    h_sol = 65.0 * np.sin(np.pi * (t % 24) / 24.0)
    return y, cs, h_sol


def test_reproductibilite():
    m = _extraire_socle()
    y, cs, h_sol = _serie_ghi(360, seed=5)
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
    m = _extraire_socle()
    z = np.zeros(120)
    h_sol = np.zeros(120)
    p = m["persistance"](z, h_sol)
    sp = m["SP"](z, z, h_sol)
    assert p.ndim == 1 and len(p) == len(z) - 1 and np.all(np.isfinite(p))
    assert sp.ndim == 1 and len(sp) == len(z) - 1 and np.all(np.isfinite(sp))
    for fn in ("nmbe", "nmae", "nrmse"):
        val = m[fn](z, z)
        assert np.isfinite(val) or np.isnan(val)


def test_donnees_bruitees():
    m = _extraire_socle()
    y, cs, h_sol = _serie_ghi(480, seed=6)
    pred0 = m["prevision_ar"](y[:300], y[300:], cs[300:], p=2, avg=1, rules="clip", h_sol_to_pred=h_sol[300:])
    y_ref = y[300:][-len(pred0):]
    rmse0 = m["nrmse"](y_ref, pred0)
    assert np.isfinite(rmse0)
    for sigma in (15.0, 45.0, 90.0, 160.0):
        rng = np.random.default_rng(int(sigma))
        y_b = np.maximum(0.0, y + rng.normal(0.0, sigma, size=y.shape))
        pred_b = m["prevision_ar"](y_b[:300], y_b[300:], cs[300:], p=2, avg=1, rules="clip", h_sol_to_pred=h_sol[300:])
        y_b_ref = y_b[300:][-len(pred_b):]
        err = m["nrmse"](y_b_ref, pred_b)
        assert np.isfinite(err) and err > 0.0


def test_stress():
    m = _extraire_socle()
    y, cs, h_sol = _serie_ghi(120, seed=7)
    y_nan = y.copy()
    y_nan[12] = np.nan
    assert np.isnan(m["persistance"](y_nan, h_sol)).any()

    y_inf = y.copy()
    y_inf[30] = -np.inf
    sp_inf = m["SP"](y_inf, cs, h_sol)
    assert sp_inf.ndim == 1 and len(sp_inf) == len(y_inf) - 1

    y_pic = y.copy()
    y_pic[50] = 5e6
    assert m["nrmse"](y_pic[1:], y[:-1]) > 500.0


def test_derive():
    m = _extraire_socle()
    y_2006, cs, h_sol = _serie_ghi(480, seed=8)
    pred_2006 = m["prevision_ar"](y_2006[:300], y_2006[300:], cs[300:], p=2, avg=1, rules="clip", h_sol_to_pred=h_sol[300:])
    y_2006_ref = y_2006[300:][-len(pred_2006):]
    rmse_2006 = m["nrmse"](y_2006_ref, pred_2006)

    y_2007 = np.maximum(0.0, y_2006 * 0.55 + 140.0)
    pred_2007 = m["prevision_ar"](y_2007[:300], y_2007[300:], cs[300:], p=2, avg=1, rules="clip", h_sol_to_pred=h_sol[300:])
    y_2007_ref = y_2007[300:][-len(pred_2007):]
    rmse_2007 = m["nrmse"](y_2007_ref, pred_2007)
    assert np.isfinite(rmse_2006) and np.isfinite(rmse_2007)
    assert rmse_2007 > rmse_2006 * 1.15


if __name__ == "__main__":
    for fn in (test_reproductibilite, test_zeros_en_entree, test_donnees_bruitees, test_stress, test_derive):
        fn()
    print("OK : test_suite_code_final.py")
