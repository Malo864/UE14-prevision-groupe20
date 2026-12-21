from pathlib import Path
import ast
import numpy as np
import pandas as pd

DOSSIER = Path(__file__).resolve().parent


def _extraire_elm_et_utils():
    src = (DOSSIER / "modeleELM_annexe.py").read_text(encoding="utf-8", errors="replace")
    tree = ast.parse(src)
    wanted = [
        n for n in tree.body
        if (isinstance(n, ast.ClassDef) and n.name == "ELM")
        or (isinstance(n, ast.FunctionDef) and n.name in {"nrmse", "reconstruction", "contraintes"})
    ]
    mod = ast.Module(body=wanted, type_ignores=[])
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import Ridge
    from scipy.special import expit
    ns = {"np": np, "pd": pd, "StandardScaler": StandardScaler, "Ridge": Ridge, "expit": expit}
    exec(compile(mod, "modeleELM_annexe.py", "exec"), ns)
    return ns


def _jeu_donnees(n: int = 300, p: int = 4, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 1.0, size=(n, p))
    coef = np.array([0.6, -0.35, 0.2, -0.1][:p])
    y = X @ coef + 0.05 * rng.standard_normal(n)
    return X, y


def test_reproductibilite():
    ns = _extraire_elm_et_utils()
    ELM = ns["ELM"]
    X, y = _jeu_donnees(240, 4, seed=10)
    m1 = ELM(L=16, alpha=1e-2, seed=42).fit(X[:180], y[:180])
    m2 = ELM(L=16, alpha=1e-2, seed=42).fit(X[:180], y[:180])
    p1 = m1.predict(X[180:])
    p2 = m2.predict(X[180:])
    assert np.allclose(p1, p2, atol=1e-12)


def test_zeros_en_entree():
    ns = _extraire_elm_et_utils()
    ELM = ns["ELM"]
    Xz = np.zeros((50, 4))
    yz = np.zeros(50)
    m = ELM(L=8, alpha=1e-2, seed=42).fit(Xz, yz)
    pred = m.predict(Xz)
    assert pred.shape == (50,)
    assert np.all(np.isfinite(pred))
    assert np.allclose(pred, 0.0, atol=1e-9)


def test_donnees_bruitees():
    ns = _extraire_elm_et_utils()
    ELM = ns["ELM"]
    X, y = _jeu_donnees(320, 4, seed=20)
    m = ELM(L=20, alpha=1e-2, seed=42).fit(X[:220], y[:220])
    rmses = []
    for sigma in (0.0, 0.25, 0.75, 1.5):
        rng = np.random.default_rng(int(sigma * 100) + 1)
        Xn = X[220:] + rng.normal(0.0, sigma, size=X[220:].shape)
        pred = m.predict(Xn)
        err = ns["nrmse"](y[220:], pred)
        assert np.isfinite(err)
        rmses.append(err)
    assert rmses[-1] > rmses[0] * 1.2


def test_stress():
    ns = _extraire_elm_et_utils()
    ELM = ns["ELM"]
    X, y = _jeu_donnees(120, 4, seed=30)
    m = ELM(L=12, alpha=1e-2, seed=42).fit(X[:80], y[:80])

    X_nan = X[80:].copy()
    X_nan[0, 0] = np.nan
    try:
        pred_nan = m.predict(X_nan)
        assert np.isnan(pred_nan[0]), "ELM.predict devrait propager NaN sans masquage"
    except ValueError:
        pass
        
    X_pic = X[80:].copy()
    X_pic[5] = 1e4
    pred_pic = m.predict(X_pic)
    assert np.all(np.isfinite(pred_pic))


def test_derive():
    ns = _extraire_elm_et_utils()
    ELM = ns["ELM"]
    X_tr, y_tr = _jeu_donnees(200, 4, seed=40)
    X_ref, y_ref = _jeu_donnees(80, 4, seed=41)
    m = ELM(L=16, alpha=1e-2, seed=42).fit(X_tr, y_tr)
    err_ref = ns["nrmse"](y_ref, m.predict(X_ref))

    X_drift, y_drift = _jeu_donnees(80, 4, seed=42)
    X_drift = X_drift * 4.0 + 6.0
    err_drift = ns["nrmse"](y_drift, m.predict(X_drift))
    assert np.isfinite(err_ref) and np.isfinite(err_drift)
    assert err_drift > err_ref * 1.5


if __name__ == "__main__":
    for fn in (test_reproductibilite, test_zeros_en_entree, test_donnees_bruitees, test_stress, test_derive):
        fn()
    print("OK : test_suite_new_methods.py")
