"""
The estimator configurations compared in the paper.

Each entry of ``METHODS`` maps a method name to a factory

    make(X_target, X_pos, X_neg, random_state) -> unfitted estimator

The runners call ``.fit()`` and read ``.pi_``.  The names are those
stored in the result files; their manuscript names are in
``experiments/names.py``.

Scoring criterion used to select (gamma, lambda):

* no tag     -> ``plug_in_asvar_mixture``  (Section 6.1, item (ii): EST.VAR-MIX)
* ``_asvarPT`` -> ``plug_in_asvar``          (Section 6.1, item (i):  EST.VAR)

Ported from ``rkhs_claude/simulations_stage_2/methods.py``.
"""

import numpy as np

from experiments.names import (CIFAR_METHODS, DISPLAY_NAMES,  # noqa: F401
                               MANUSCRIPT_METHODS, METHOD_NAMES)
from ratio_rkhs_estimators import CCE, KRE, LDA, PRE, TWO, VAR, VIS

MIX = "plug_in_asvar_mixture"
PT = "plug_in_asvar"


def _with_fixed_lambda(est, lam):
    """Fix lambda at `lam` while gamma is still selected over its grid."""
    est._lambda_grid_at = lambda gamma, _lam=float(lam): np.array([_lam])
    return est


def _pre(score):
    def make(T, P, N, random_state):
        return PRE(T, P, N, kernel="rbf", UorV="U", gamma_method="grid",
                   score=score, random_state=random_state)
    return make


def _kre(score):
    def make(T, P, N, random_state):
        return KRE(T, P, N, kernel="rbf", UorV="U", gamma_method="grid",
                   score=score, random_state=random_state)
    return make


def make_PRE_V_laplace(T, P, N, random_state):
    return PRE(T, P, N, kernel="laplacian", UorV="V", gamma=1.0 / T.shape[1],
               gamma_method="manual", random_state=random_state)


def _weighted(cls, score, test_size=0.0, LOO=False):
    def make(T, P, N, random_state):
        return cls(T, P, N, kernel="rbf", UorV="U", gamma_method="grid",
                   score=score, test_size=test_size, LOO=LOO,
                   random_state=random_state)
    return make


def _two(lam):
    def make(T, P, N, random_state):
        est = TWO(T, P, N, kernel="rbf", UorV="U", gamma_method="grid", score=MIX,
                  fix_lambda_zero=(lam == 0), random_state=random_state)
        return est if lam == 0 else _with_fixed_lambda(est, lam)
    return make


def _cce(lam):
    def make(T, P, N, random_state):
        est = CCE(T, P, N, kernel="rbf", UorV="U", gamma_method="grid", score=MIX,
                  fix_lambda_zero=(lam == 0), c_plus=2, c_minus=2,
                  cluster_random_state=random_state, random_state=random_state)
        return est if lam == 0 else _with_fixed_lambda(est, lam)
    return make


def make_LDA(T, P, N, random_state):
    return LDA(T, P, N, kernel="rbf", UorV="U", gamma_method="grid",
               score="lda", random_state=random_state)


# Order = order of the last axis of the stored result arrays.  Do not change.
METHODS = {
    "PRE_U_grid":            _pre(MIX),
    "PRE_U_grid_asvarPT":    _pre(PT),
    "PRE_V_laplace_1op":     make_PRE_V_laplace,
    "KRE_U_grid":            _kre(MIX),
    "KRE_U_grid_asvarPT":    _kre(PT),
    "VAR":                   _weighted(VAR, MIX),
    "VAR_split":             _weighted(VAR, MIX, test_size=0.3),
    "VAR_split_LOO":         _weighted(VAR, MIX, test_size=0.3, LOO=True),
    "VAR_asvarPT":           _weighted(VAR, PT),
    "VAR_asvarPT_split":     _weighted(VAR, PT, test_size=0.3),
    "VAR_asvarPT_split_LOO": _weighted(VAR, PT, test_size=0.3, LOO=True),
    "VIS":                   _weighted(VIS, MIX),
    "VIS_LOO":               _weighted(VIS, MIX, LOO=True),
    "VIS_split":             _weighted(VIS, MIX, test_size=0.3),
    "VIS_split_LOO":         _weighted(VIS, MIX, test_size=0.3, LOO=True),
    "TWO_grid_lam0":         _two(0),
    "TWO_grid_lam1em4":      _two(1e-4),
    "CCE_grid_lam0":         _cce(0),
    "CCE_grid_lam1em4":      _cce(1e-4),
    "LDA":                   make_LDA,
}

assert list(METHODS) == METHOD_NAMES
