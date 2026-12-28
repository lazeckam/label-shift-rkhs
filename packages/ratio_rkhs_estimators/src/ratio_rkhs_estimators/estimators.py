"""
=========================================================
Ratio-type RKHS estimators of label shift
=========================================================

Each estimator is a ratio estimator

    pi_target = (P'g - P-g) / (P+g - P-g)

with a different choice of the function g.

All estimators except KRE use a g that is a combination of kernels
centred at the source sample y_1, ..., y_n (n = n_+ + n_-):

    g(x) = sum_j a_j K(x, y_j),

and they differ in how the coefficient vector a is chosen (for PRE,
a_j = 1/n_+ on P+ and -1/n_- on P-, i.e. g = Phi(P+) - Phi(P-)).

KRE is a ratio estimator for

    g = u / ||u|| + v / ||v||,   u = Phi(P') - Phi(P-),  v = Phi(P+) - Phi(P-).

This g also involves the target sample, so it is not of the form above.
KRE is therefore computed from its closed form

    pi_target = sqrt( D(P', P-) / D(P+, P-) ).

Hyperparameter selection
------------------------
For every estimator that has hyperparameters (gamma for all kernels,
lambda for the weighted methods), the procedure is:

    1.  At each candidate gamma, the PRE estimate is used as the reference
        pi that is plugged into the score (and into the weight formula of the
        weighted methods).

    2.  Candidate (gamma, lambda) values are scored on a grid.  The score is one of
            'plug_in_asvar'         -- ASVAR with Var_P[g] from target sample
            'plug_in_asvar_mixture' -- ASVAR with Var_P[g] from the mixture
                                       decomposition (no target variance)
            'lda'                   -- Fisher criterion (default for LDA)

    3.  At the chosen (gamma_opt, lambda_opt) the weights are fit on the
        full sample and pi is computed from them.  With LOO=True the
        weights are additionally refit once per source point with that
        point left out. The source means of g are then computed from
        these leave-one-out values (the target mean still uses the
        full-sample weights).

Lambda grid
-----------
Lambda candidates are taken as quantiles of |N_ij|
at the listed probabilities:

    [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9].

This is the grid of Vaz et al. (2019).

Implemented methods
-------------------
    PRE   g(x) = <phi(x), Phi(P+) - Phi(P-)>                      (no w)
    KRE   closed-form kernel ratio estimator                      (no w)
    VAR   g(x) = sum_j w_j <phi(x), phi(y_j)>, w minimises ASVAR
    VIS   like VAR but only the source piece of ASVAR (Vaz et al., 2019)
    LDA   like VAR but w from kernel LDA in the source space
    TWO   g(x) = w+ <phi(x), Phi(P+)> + w- <phi(x), Phi(P-)>
    CCE   g(x) like TWO but with c+ / c- class-conditional clusters
"""

# =========================================================
# 1. Imports
# =========================================================
from __future__ import annotations

import numpy as np
from sklearn.metrics.pairwise import pairwise_kernels
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from scipy.optimize import minimize_scalar
from scipy.spatial.distance import pdist


_GAMMA_QUANTILES = np.array([0.01, 0.015, 0.02, 0.025, 0.05, 0.1, 0.2,
                             0.25, 0.5, 0.75, 0.9, 0.95, 0.99])
_LAMBDA_QUANTILES = np.array([0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6,
                              0.7, 0.8, 0.9])


# =========================================================
# 2. Helper functions
# =========================================================
def U_X_X(K_XX: np.ndarray) -> float:
    """U-statistic estimate of E K(X, X') from a same-sample kernel matrix."""
    n = K_XX.shape[0]
    if n < 2:
        return float("nan")
    return (np.sum(K_XX) - np.trace(K_XX)) / (n * (n - 1))


def V_X_X(K_XX: np.ndarray) -> float:
    """V-statistic estimate of E K(X, X') (includes diagonal)."""
    return float(np.mean(K_XX))


def U_X_Y(K_XY: np.ndarray) -> float:
    """Sample mean of a cross-sample kernel matrix (no diagonal issue)."""
    return float(np.mean(K_XY))


def _gamma_quantile_grid(X_pos: np.ndarray,
                         X_neg: np.ndarray,
                         kernel: str,
                         quantiles: np.ndarray | None = None,
                         max_n: int = 500,
                         rng: np.random.Generator | None = None) -> np.ndarray:
    """Grid of candidate gamma values from pairwise distances on stacked source."""
    if quantiles is None:
        quantiles = _GAMMA_QUANTILES
    rng = np.random.default_rng(rng)
    Xs = np.vstack((X_pos, X_neg))
    if Xs.shape[0] > max_n:
        idx = rng.choice(Xs.shape[0], size=max_n, replace=False)
        Xs = Xs[idx]
    if kernel == "rbf":
        d = pdist(Xs) ** 2
    elif kernel == "laplacian":
        d = pdist(Xs)
    else:
        raise ValueError(f"unsupported kernel '{kernel}' for quantile grid")
    d = d[d > 0]
    if d.size == 0:
        return np.array([1.0 / Xs.shape[1]])
    gammas = 1/np.quantile(d, quantiles)
    return gammas[gammas > 0]


def _lambda_quantile_grid(N: np.ndarray,
                          quantiles: np.ndarray | None = None) -> np.ndarray:
    """
    Grid of candidate lambda values from quantiles of the absolute values
    of the entries of the matrix N.
    """
    if quantiles is None:
        quantiles = _LAMBDA_QUANTILES
    absN = np.abs(N).ravel()
    absN = absN[absN > 1e-12]
    if absN.size == 0:
        return np.array([1e-6])
    return np.quantile(absN, quantiles)


# =========================================================
# 3. Base estimator
# =========================================================
class _BaseRKHSEstimator:
    """
    Common computations for all estimators: kernel matrices, the mean
    vectors mu_+ and mu_-, the covariance matrices Sigma_T, Sigma_+ and
    Sigma_-, and the plug-in asymptotic variance.

    The function g of the ratio estimator is written as

        g(x) = sum_j a_j K(x, y_j),

    where y_1, ..., y_n are the source points and a is a coefficient vector.  Each
    subclass chooses a: PRE uses fixed weights (1/n_+ and -1/n_-); VAR,
    VIS, TWO, CCE and LDA compute a by optimisation.  KRE is not of this
    form and uses the PRE coefficients only for scoring (as the estimated
    asymptotic variance of PRE, which is the same as that of KRE).
    """

    def __init__(self,
                 X_target: np.ndarray,
                 X_source_positive: np.ndarray,
                 X_source_negative: np.ndarray,
                 kernel: str = "rbf",
                 gamma: float | None = None,
                 UorV: str = "U"):
        if UorV not in ("U", "V"):
            raise ValueError("UorV must be 'U' or 'V'")
        self.X_target = np.asarray(X_target)
        self.X_source_positive = np.asarray(X_source_positive)
        self.X_source_negative = np.asarray(X_source_negative)
        self.kernel = kernel
        self.gamma = gamma
        self.UorV = UorV

        self.n_target = self.X_target.shape[0]
        self.n_positive = self.X_source_positive.shape[0]
        self.n_negative = self.X_source_negative.shape[0]
        self.n_source = self.n_positive + self.n_negative
        self.p = self.X_target.shape[1]

        self._kernels_computed = False

    # ----- kernel matrices -----
    def _kparams(self):
        return {"gamma": self.gamma} if self.gamma is not None else {}

    def compute_kernels(self):
        """Compute and cache all kernel matrices needed by the methods."""
        if self._kernels_computed:
            return
        kp = self._kparams()
        Xs = np.vstack((self.X_source_positive, self.X_source_negative))
        self.X_source = Xs
        self.K_TS = pairwise_kernels(self.X_target, Xs, metric=self.kernel, **kp)
        self.K_PS = pairwise_kernels(self.X_source_positive, Xs, metric=self.kernel, **kp)
        self.K_NS = pairwise_kernels(self.X_source_negative, Xs, metric=self.kernel, **kp)
        self.K_SS = pairwise_kernels(Xs, Xs, metric=self.kernel, **kp)
        self.K_TT = pairwise_kernels(self.X_target, self.X_target,
                                     metric=self.kernel, **kp)
        self.K_PP = self.K_PS[:, :self.n_positive]
        self.K_NN = self.K_NS[:, self.n_positive:]
        self.K_PN = self.K_PS[:, self.n_positive:]
        self._kernels_computed = True

    def mu_T(self) -> np.ndarray:
        """E_target K(X, y_j) for each j in source. No diagonal issue."""
        self.compute_kernels()
        return self.K_TS.mean(axis=0)

    def mu_P(self) -> np.ndarray:
        """E_P+ K(X, y_j) for each source point y_j.  U version: for the
        columns where y_j is a positive point, the term K(y_j, y_j) is
        left out and the sum is divided by n_+ - 1."""
        self.compute_kernels()
        K = self.K_PS
        if self.UorV == "V":
            return K.mean(axis=0)
        # U: for source columns coming from P+ (the first n_+), exclude the
        # diagonal contribution K(X+_i, X+_i) from the column sum.
        col_sum = K.sum(axis=0)
        denom = np.full(self.n_source, self.n_positive, dtype=float)
        # P+ block: drop self term
        diag_p = np.diag(self.K_PP)            # length n_+
        col_sum[:self.n_positive] -= diag_p
        denom[:self.n_positive] = self.n_positive - 1
        return col_sum / denom

    def mu_N(self) -> np.ndarray:
        """E_P- K(X, y_j) for each source point y_j.  U version: for the
        columns where y_j is a negative point, the term K(y_j, y_j) is
        left out and the sum is divided by n_- - 1."""
        self.compute_kernels()
        K = self.K_NS
        if self.UorV == "V":
            return K.mean(axis=0)
        col_sum = K.sum(axis=0)
        denom = np.full(self.n_source, self.n_negative, dtype=float)
        diag_n = np.diag(self.K_NN)
        col_sum[self.n_positive:] -= diag_n
        denom[self.n_positive:] = self.n_negative - 1
        return col_sum / denom

    # ----- pi estimation and plug-in ASVAR -----
    def estimate_pi_from_a(self, a: np.ndarray, clip: bool = True) -> float:
        mu_T, mu_P, mu_N = self.mu_T(), self.mu_P(), self.mu_N()
        num = float(a @ (mu_T - mu_N))
        den = float(a @ (mu_P - mu_N))
        if abs(den) < 1e-12:
            return float("nan")
        pi = num / den
        return float(np.clip(pi, 0.0, 1.0)) if clip else float(pi)

    def _var_g(self, K_DS: np.ndarray, a: np.ndarray, self_diag: np.ndarray | None) -> float:
        """
        Sample variance of g(X_i) = sum_j a_j K(X_i, y_j) over the points
        X_i of sample D (rows of K_DS).  In U mode for D = P+ or P-, pass
        self_diag[i] = a_i K(X_i, X_i) to drop the term where X_i is paired
        with itself.
        """
        g = K_DS @ a
        if self_diag is not None:
            g = g - self_diag
        if g.size < 2:
            return 0.0
        ddof = 1 if self.UorV == "U" else 0
        return float(np.var(g, ddof=ddof))

    def asvar_plug_in(self, a: np.ndarray, pi: float | None = None,
                      clip_pi: bool = True) -> float:
        """
        Plug-in ASVAR(T) with Var_P[g] estimated directly from the target
        sample:

            ASVAR = ( sigma_T^2       / n_T
                    + pi^2     sigma_P+^2 / n_+
                    + (1-pi)^2 sigma_P-^2 / n_- ) / delta^2.

        pi is plugged in as given (during selection, the PRE reference pi);
        if None, it is estimated from a.
        """
        self.compute_kernels()
        if pi is None:
            pi = self.estimate_pi_from_a(a, clip=clip_pi)

        # No diagonal issue for target.
        sigma2_T = self._var_g(self.K_TS, a, None)

        # In U mode, subtract self-term contributions for the within-sample piece.
        if self.UorV == "U":
            a_pos = a[:self.n_positive]
            a_neg = a[self.n_positive:]
            self_p = a_pos * np.diag(self.K_PP)
            self_n = a_neg * np.diag(self.K_NN)
        else:
            self_p = self_n = None
        sigma2_P = self._var_g(self.K_PS, a, self_p)
        sigma2_N = self._var_g(self.K_NS, a, self_n)

        mu_P, mu_N = self.mu_P(), self.mu_N()
        delta = float(a @ (mu_P - mu_N))
        delta2 = delta ** 2 + 1e-12

        num = (sigma2_T / self.n_target
               + pi ** 2 * sigma2_P / self.n_positive
               + (1.0 - pi) ** 2 * sigma2_N / self.n_negative)
        return num / delta2

    def asvar_plug_in_mixture(self, a: np.ndarray, pi: float | None = None,
                              clip_pi: bool = True) -> float:
        """
        Plug-in ASVAR(T) computed without estimating any variance on the
        target sample.  Uses the mixture decomposition

            Var_P[g] = pi * sigma_P+^2 + (1-pi) * sigma_P-^2 + pi(1-pi) * delta^2

        so that the formula reduces to

            ASVAR =  pi (1 - pi) / n_T
                   + (sigma_P+^2 / delta^2) * ( pi    / n_T + pi^2     / n_+ )
                   + (sigma_P-^2 / delta^2) * ((1-pi) / n_T + (1-pi)^2 / n_- ).

        The target sample is then only used through n_T (and through pi if
        you let it be estimated from the data).
        """
        self.compute_kernels()
        if pi is None:
            pi = self.estimate_pi_from_a(a, clip=clip_pi)

        if self.UorV == "U":
            a_pos = a[:self.n_positive]
            a_neg = a[self.n_positive:]
            self_p = a_pos * np.diag(self.K_PP)
            self_n = a_neg * np.diag(self.K_NN)
        else:
            self_p = self_n = None
        sigma2_Pp = self._var_g(self.K_PS, a, self_p)
        sigma2_Pn = self._var_g(self.K_NS, a, self_n)

        mu_P, mu_N = self.mu_P(), self.mu_N()
        delta = float(a @ (mu_P - mu_N))
        delta2 = delta ** 2 + 1e-12

        return (pi * (1.0 - pi) / self.n_target
                + sigma2_Pp / delta2 * (pi / self.n_target
                                        + pi ** 2 / self.n_positive)
                + sigma2_Pn / delta2 * ((1.0 - pi) / self.n_target
                                        + (1.0 - pi) ** 2 / self.n_negative))

    def score_lda(self, a: np.ndarray) -> float:
        """
        Fisher's LDA criterion:

            J_LDA(g)  =  (sigma_P+^2 + sigma_P-^2) / (mu_P+ - mu_P-)^2,

        i.e. the within-class scatter (the unweighted sum of the two class
        variances of g) divided by the squared between-class mean gap.  Minimising this score is
        the same as maximising Fisher's Rayleigh quotient
        (mu_+ - mu_-)^2 / (sigma_+^2 + sigma_-^2).
        """
        self.compute_kernels()
        if self.UorV == "U":
            a_pos = a[:self.n_positive]
            a_neg = a[self.n_positive:]
            self_p = a_pos * np.diag(self.K_PP)
            self_n = a_neg * np.diag(self.K_NN)
        else:
            self_p = self_n = None
        sigma2_P = self._var_g(self.K_PS, a, self_p)
        sigma2_N = self._var_g(self.K_NS, a, self_n)

        mu_P, mu_N = self.mu_P(), self.mu_N()
        delta = float(a @ (mu_P - mu_N))
        delta2 = delta ** 2 + 1e-12
        return (sigma2_P + sigma2_N) / delta2

    # ----- centred 2nd-moment matrices used by the weighted methods -----
    def Sigma_T(self) -> np.ndarray:
        """Sample covariance of K(X, source) under X ~ target."""
        self.compute_kernels()
        K = self.K_TS
        m = K.mean(axis=0)
        # Same as np.cov(K, rowvar=False, ddof=0) but cheaper for our shapes.
        return (K.T @ K) / self.n_target - np.outer(m, m)

    def Sigma_P(self) -> np.ndarray:
        self.compute_kernels()
        K = self.K_PS
        m = self.mu_P()
        return (K.T @ K) / self.n_positive - np.outer(m, m)

    def Sigma_N(self) -> np.ndarray:
        self.compute_kernels()
        K = self.K_NS
        m = self.mu_N()
        return (K.T @ K) / self.n_negative - np.outer(m, m)


# =========================================================
# 4. Gamma / lambda selection mixin
# =========================================================
class _SelectionMixin:
    """
    Hyperparameter selection for (gamma, lambda).

    The selection procedure:

        1.  A reference pi is computed once per gamma using PRE.
            PRE has no lambda, so it can't be 'tuned' into a degenerate fit
            and gives a reliable estimate to plug into the ASVAR score.

        2.  (gamma, lambda) candidates are scored on a grid (or via numerical
            optimisation), using that fixed reference pi.

        3.  Weights are fit at the chosen (gamma_opt, lambda_opt) and pi
            is computed once more from the fitted weights.

    Two parameters control the procedure.

    gamma_method
        Strategy for choosing gamma:

        'grid'          : grid search; choose gamma minimising `score`.
        'one_over_p'    : single gamma = 1/p, no search.
        'numerical'     : 1-D bounded minimisation of `score` over the
                          bandwidth interval suggested by the grid.
        'manual'        : use the user-supplied gamma; no search.

    score
        Objective minimised when scoring (gamma, lambda) candidates:

        'plug_in_asvar'         : default; uses asvar_plug_in, which estimates
                                  Var_P[g] from the target sample directly.
        'plug_in_asvar_mixture' : uses asvar_plug_in_mixture, which expands
                                  Var_P[g] = pi*sigma_+^2 + (1-pi)*sigma_-^2
                                  + pi(1-pi)*delta^2, so the target sample
                                  contributes only through n_T.
        'lda'                   : Fisher's LDA criterion (default for LDA).

    Lambda is selected on a grid of quantiles of |N_ij| (entries of the
    method-specific matrix N), unless `fix_lambda_zero=True`.
    """

    # Subclasses must define:
    #     _solve_weights(gamma, lambda_)      -> coefficient vector a
    #     _N_for_lambda_grid(gamma)           -> matrix N (or None for no lambda)
    #     _supports_lambda                    -> bool

    # ----- gamma grid -----
    def _gamma_grid(self) -> np.ndarray:
        if self.gamma_grid is not None:
            return np.asarray(self.gamma_grid, dtype=float)
        return _gamma_quantile_grid(self.X_source_positive,
                                    self.X_source_negative,
                                    self.kernel,
                                    rng=self.random_state)

    # ----- a generic build-an-estimator-at-gamma helper -----
    def _clone_at(self, gamma: float, X_T=None, X_P=None, X_N=None):
        """Return a fresh estimator of *the same class* at a new gamma."""
        X_T = self.X_target if X_T is None else X_T
        X_P = self.X_source_positive if X_P is None else X_P
        X_N = self.X_source_negative if X_N is None else X_N
        return self._clone_class()(X_T, X_P, X_N,
                                   kernel=self.kernel,
                                   gamma=gamma,
                                   UorV=self.UorV,
                                   **self._clone_extra_kwargs())

    def _clone_class(self):
        return self.__class__

    def _clone_extra_kwargs(self) -> dict:
        """Subclasses can override to pass method-specific kwargs to clones."""
        return {}

    # ----- score for a single (gamma, lambda) -----
    def _score_one(self, gamma: float, lambda_: float | None) -> float:
        """
        Score one (gamma, lambda) combination using self.score on either the
        full data or a train / test split.
        """
        if self.test_size and self.test_size > 0.0:
            return self._score_one_split(gamma, lambda_)
        return self._score_one_full(gamma, lambda_)

    # ----- reference pi per gamma (cached) -----
    def _pi_ref_at(self, est: _BaseRKHSEstimator, gamma: float) -> float:
        """
        Reference pi plugged into the ASVAR score of candidate
        (gamma, lambda) combinations: the PRE estimate at the current gamma.
        Cached per (id(est), gamma) so each clone computes it once.
        """
        if not hasattr(self, "_pi_ref_cache_"):
            self._pi_ref_cache_ = {}
        key = (id(est), float(gamma))
        if key in self._pi_ref_cache_:
            return self._pi_ref_cache_[key]
        a_pre = np.concatenate([np.full(est.n_positive, 1.0 / est.n_positive),
                                -np.full(est.n_negative, 1.0 / est.n_negative)])
        pi = est.estimate_pi_from_a(a_pre, clip=True)
        self._pi_ref_cache_[key] = pi
        return pi

    def _score_one_full(self, gamma: float, lambda_: float | None) -> float:
        est = self._clone_at(gamma)
        est.compute_kernels()
        a = est._solve_weights(gamma, lambda_)
        if self.score == "plug_in_asvar":
            pi_ref = self._pi_ref_at(est, gamma)
            return est.asvar_plug_in(a, pi=pi_ref)
        if self.score == "plug_in_asvar_mixture":
            pi_ref = self._pi_ref_at(est, gamma)
            return est.asvar_plug_in_mixture(a, pi=pi_ref)
        if self.score == "lda":
            return est.score_lda(a)
        raise ValueError(f"unknown score '{self.score}'")

    def _split_seed(self) -> int:
        """
        Seed of the train / test split.  Identical for every candidate
        (gamma, lambda), so that all candidates are scored on the same split.
        """
        if self.random_state is not None:
            rng = np.random.default_rng(self.random_state)
            return int(rng.integers(0, 2 ** 31 - 1))
        if getattr(self, "_split_seed_", None) is None:
            self._split_seed_ = int(np.random.default_rng().integers(0, 2 ** 31 - 1))
        return self._split_seed_

    def _score_one_split(self, gamma: float, lambda_: float | None) -> float:
        """
        Out-of-sample evaluation.  Fit weights on the TRAIN portion (whose
        source set defines the kernel basis), then evaluate g, the means,
        and the ASVAR plug-in on the held-out TEST samples using kernels
        between TEST points and the TRAIN source.
        """
        seed = self._split_seed()
        Tp_tr, Tp_te = train_test_split(self.X_target,
                                        test_size=self.test_size,
                                        random_state=seed)
        Pp_tr, Pp_te = train_test_split(self.X_source_positive,
                                        test_size=self.test_size,
                                        random_state=seed + 1)
        Np_tr, Np_te = train_test_split(self.X_source_negative,
                                        test_size=self.test_size,
                                        random_state=seed + 2)

        est_tr = self._clone_at(gamma, Tp_tr, Pp_tr, Np_tr)
        est_tr.compute_kernels()
        a_tr = est_tr._solve_weights(gamma, lambda_)

        if self.score == "plug_in_asvar":
            return self._asvar_on_test(a_tr, est_tr, Tp_te, Pp_te, Np_te, gamma)
        if self.score == "plug_in_asvar_mixture":
            return self._asvar_on_test_mixture(a_tr, est_tr,
                                               Tp_te, Pp_te, Np_te, gamma)
        if self.score == "lda":
            return self._lda_on_test(a_tr, est_tr, Pp_te, Np_te, gamma)
        raise ValueError(f"unknown score '{self.score}'")

    # ----- helpers that evaluate a TRAIN-fitted vector on TEST samples -----
    def _eval_g_on_test(self, a_tr: np.ndarray,
                        X_test: np.ndarray, X_source_tr: np.ndarray,
                        gamma: float) -> np.ndarray:
        kp = {"gamma": gamma} if gamma is not None else {}
        K_test_tr = pairwise_kernels(X_test, X_source_tr,
                                     metric=self.kernel, **kp)
        return K_test_tr @ a_tr

    def _asvar_on_test(self, a_tr, est_tr, Tp_te, Pp_te, Np_te, gamma) -> float:
        Xs_tr = est_tr.X_source
        g_T = self._eval_g_on_test(a_tr, Tp_te, Xs_tr, gamma)
        g_P = self._eval_g_on_test(a_tr, Pp_te, Xs_tr, gamma)
        g_N = self._eval_g_on_test(a_tr, Np_te, Xs_tr, gamma)
        n_T_te = Tp_te.shape[0]
        n_P_te = Pp_te.shape[0]
        n_N_te = Np_te.shape[0]
        mu_T_g = float(g_T.mean())
        mu_P_g = float(g_P.mean())
        mu_N_g = float(g_N.mean())
        delta = mu_P_g - mu_N_g
        delta2 = delta ** 2 + 1e-12
        ddof = 1 if self.UorV == "U" else 0
        sigma2_T = float(np.var(g_T, ddof=ddof)) if n_T_te > 1 else 0.0
        sigma2_P = float(np.var(g_P, ddof=ddof)) if n_P_te > 1 else 0.0
        sigma2_N = float(np.var(g_N, ddof=ddof)) if n_N_te > 1 else 0.0
        # Reference pi for scoring -- compute the PRE pi on the TRAIN
        # source applied to the TEST samples (so the score reflects the
        # held-out distribution rather than the fit on train).
        pi_ref = self._pi_ref_on_test(est_tr, Tp_te, Pp_te, Np_te, gamma)
        num = (sigma2_T / n_T_te
               + pi_ref ** 2 * sigma2_P / n_P_te
               + (1.0 - pi_ref) ** 2 * sigma2_N / n_N_te)
        return num / delta2

    def _asvar_on_test_mixture(self, a_tr, est_tr, Tp_te, Pp_te, Np_te,
                               gamma) -> float:
        """
        Same idea as `_asvar_on_test` but the target-side variance is
        decomposed via the mixture identity

            Var_P[g] = pi * sigma_+^2 + (1-pi) * sigma_-^2 + pi(1-pi)*delta^2

        so that no sample variance is computed on the (held-out) target fold.
        """
        Xs_tr = est_tr.X_source
        g_P = self._eval_g_on_test(a_tr, Pp_te, Xs_tr, gamma)
        g_N = self._eval_g_on_test(a_tr, Np_te, Xs_tr, gamma)
        n_T_te = Tp_te.shape[0]
        n_P_te = Pp_te.shape[0]
        n_N_te = Np_te.shape[0]
        mu_P_g = float(g_P.mean())
        mu_N_g = float(g_N.mean())
        delta = mu_P_g - mu_N_g
        delta2 = delta ** 2 + 1e-12
        ddof = 1 if self.UorV == "U" else 0
        sigma2_P = float(np.var(g_P, ddof=ddof)) if n_P_te > 1 else 0.0
        sigma2_N = float(np.var(g_N, ddof=ddof)) if n_N_te > 1 else 0.0
        pi_ref = self._pi_ref_on_test(est_tr, Tp_te, Pp_te, Np_te, gamma)
        return (pi_ref * (1.0 - pi_ref) / n_T_te
                + sigma2_P / delta2 * (pi_ref / n_T_te
                                       + pi_ref ** 2 / n_P_te)
                + sigma2_N / delta2 * ((1.0 - pi_ref) / n_T_te
                                       + (1.0 - pi_ref) ** 2 / n_N_te))

    def _lda_on_test(self, a_tr, est_tr, Pp_te, Np_te, gamma) -> float:
        """Fisher's LDA criterion evaluated on held-out class samples."""
        Xs_tr = est_tr.X_source
        g_P = self._eval_g_on_test(a_tr, Pp_te, Xs_tr, gamma)
        g_N = self._eval_g_on_test(a_tr, Np_te, Xs_tr, gamma)
        n_P_te = Pp_te.shape[0]
        n_N_te = Np_te.shape[0]
        mu_P_g = float(g_P.mean())
        mu_N_g = float(g_N.mean())
        delta = mu_P_g - mu_N_g
        delta2 = delta ** 2 + 1e-12
        ddof = 1 if self.UorV == "U" else 0
        sigma2_P = float(np.var(g_P, ddof=ddof)) if n_P_te > 1 else 0.0
        sigma2_N = float(np.var(g_N, ddof=ddof)) if n_N_te > 1 else 0.0
        return (sigma2_P + sigma2_N) / delta2

    def _pi_ref_on_test(self, est_tr, Tp_te, Pp_te, Np_te, gamma) -> float:
        n_p_tr = est_tr.n_positive
        n_n_tr = est_tr.n_negative
        a_pre = np.concatenate([np.full(n_p_tr, 1.0 / n_p_tr),
                                -np.full(n_n_tr, 1.0 / n_n_tr)])
        g_T = self._eval_g_on_test(a_pre, Tp_te, est_tr.X_source, gamma).mean()
        g_P = self._eval_g_on_test(a_pre, Pp_te, est_tr.X_source, gamma).mean()
        g_N = self._eval_g_on_test(a_pre, Np_te, est_tr.X_source, gamma).mean()
        den = g_P - g_N
        if abs(den) < 1e-12:
            return 0.5
        return float(np.clip((g_T - g_N) / den, 0.0, 1.0))

    # ----- top-level selection -----
    def _select(self):
        # ----- gamma loop -----
        if self.gamma_method == "one_over_p":
            gamma_grid = np.array([1.0 / self.p])
        elif self.gamma_method == "manual":
            if self.gamma is None:
                raise ValueError("gamma_method='manual' requires gamma to be set")
            gamma_grid = np.array([float(self.gamma)])
        elif self.gamma_method == "numerical":
            # use the quantile grid only to bracket the bandwidth range
            g_range = self._gamma_grid()
            res = minimize_scalar(
                lambda g: self._score_one(g, self._lambda_at_gamma(g)
                                          if self._supports_lambda else None),
                bounds=(float(g_range.min()), float(g_range.max())),
                method="bounded", options={"xatol": 1e-6})
            self.gamma_opt_ = float(res.x)
            self.lambda_opt_ = self._lambda_at_gamma(self.gamma_opt_) \
                if self._supports_lambda else None
            self.score_history_ = None
            return
        elif self.gamma_method == "grid":
            gamma_grid = self._gamma_grid()
        else:
            raise ValueError(f"unknown gamma_method '{self.gamma_method}'")

        # ----- (gamma, lambda) grid scoring -----
        best = (np.inf, None, None)
        history = []
        for g in gamma_grid:
            if self._supports_lambda and not self.fix_lambda_zero:
                lam_grid = self._lambda_grid_at(g)
            elif self._supports_lambda and self.fix_lambda_zero:
                lam_grid = [0.0]
            else:
                lam_grid = [None]
            for lam in lam_grid:
                s = self._score_one(g, lam)
                history.append((g, lam, s))
                if s < best[0]:
                    best = (s, g, lam)
        self.gamma_opt_ = best[1]
        self.lambda_opt_ = best[2]
        self.score_history_ = history

    def _lambda_grid_at(self, gamma: float) -> np.ndarray:
        N = self._N_for_lambda_grid(gamma)
        if N is None:
            return np.array([0.0])
        return _lambda_quantile_grid(N)

    def _lambda_at_gamma(self, gamma: float) -> float:
        if not self._supports_lambda or self.fix_lambda_zero:
            return 0.0 if self._supports_lambda else None
        # for the 'numerical' gamma path we pick the median quantile of N
        grid = self._lambda_grid_at(gamma)
        return float(np.median(grid))


# =========================================================
# 5. PRE   --   projection estimator
# =========================================================
class PRE(_BaseRKHSEstimator, _SelectionMixin):
    """g(x) = <phi(x), Phi(P+) - Phi(P-)>.  No weights to learn."""

    _supports_lambda = False

    def __init__(self,
                 X_target, X_source_positive, X_source_negative,
                 kernel="rbf", UorV="U",
                 gamma=None,
                 gamma_method="grid",
                 gamma_grid=None,
                 score="plug_in_asvar",
                 test_size=0.0,
                 random_state=None):
        super().__init__(X_target, X_source_positive, X_source_negative,
                         kernel=kernel, gamma=gamma, UorV=UorV)
        self.gamma_method = gamma_method
        self.gamma_grid = gamma_grid
        self.score = score
        self.test_size = test_size
        self.random_state = random_state
        self.fix_lambda_zero = True   # not used; PRE has no lambda
        self.LOO = False              # not used; PRE has no weights

    # _solve_weights for PRE produces the fixed projection vector.
    def _solve_weights(self, gamma: float, lambda_: float | None) -> np.ndarray:
        a_pos = np.full(self.n_positive, 1.0 / self.n_positive)
        a_neg = -np.full(self.n_negative, 1.0 / self.n_negative)
        return np.concatenate([a_pos, a_neg])

    def _N_for_lambda_grid(self, gamma: float):
        return None

    def fit(self):
        # If the user passed an explicit gamma without requesting a search,
        # use it as-is; otherwise run the selection routine.
        if self.gamma is not None and self.gamma_method not in (
                "grid", "numerical"):
            self.gamma_opt_ = self.gamma
        else:
            self._select()
        self.gamma = self.gamma_opt_
        self._kernels_computed = False
        self.compute_kernels()
        self.a_ = self._solve_weights(self.gamma_opt_, None)
        self.pi_ = self.estimate_pi_from_a(self.a_)
        self.asvar_ = self.asvar_plug_in(self.a_, pi=self.pi_)
        return self


# =========================================================
# 6. KRE   --   kernelised ratio estimator
# =========================================================
class KRE(_BaseRKHSEstimator, _SelectionMixin):
    """Closed-form ratio estimator pi = sqrt( D(P', P-) / D(P+, P-) )."""

    _supports_lambda = False

    def __init__(self,
                 X_target, X_source_positive, X_source_negative,
                 kernel="rbf", UorV="U",
                 gamma=None,
                 gamma_method="grid",
                 gamma_grid=None,
                 score="plug_in_asvar",
                 test_size=0.0,
                 random_state=None):
        super().__init__(X_target, X_source_positive, X_source_negative,
                         kernel=kernel, gamma=gamma, UorV=UorV)
        self.gamma_method = gamma_method
        self.gamma_grid = gamma_grid
        self.score = score
        self.test_size = test_size
        self.random_state = random_state
        self.fix_lambda_zero = True
        self.LOO = False

    def _solve_weights(self, gamma, lambda_):
        # KRE does not use a g function of the form a^T k(., source); the
        # framework still needs a coefficient vector to score things uniformly.
        # We use the PRE coefficients here, so that the ASVAR scores are
        # well defined (PRE and KRE have the same asymptotic variance).
        a_pos = np.full(self.n_positive, 1.0 / self.n_positive)
        a_neg = -np.full(self.n_negative, 1.0 / self.n_negative)
        return np.concatenate([a_pos, a_neg])

    def _N_for_lambda_grid(self, gamma):
        return None

    def _D_distances(self):
        """MMD^2 quantities used by KRE."""
        self.compute_kernels()
        if self.UorV == "U":
            UTT = U_X_X(self.K_TT)
            UPP = U_X_X(self.K_PP)
            UNN = U_X_X(self.K_NN)
        else:
            UTT = V_X_X(self.K_TT)
            UPP = V_X_X(self.K_PP)
            UNN = V_X_X(self.K_NN)
        UTP = float(self.K_TS[:, :self.n_positive].mean())
        UTN = float(self.K_TS[:, self.n_positive:].mean())
        UPN = float(self.K_PN.mean())
        D_TP = UTT - 2 * UTP + UPP
        D_TN = UTT - 2 * UTN + UNN
        D_PN = UPP - 2 * UPN + UNN
        return D_TP, D_TN, D_PN

    def _pi_kre(self) -> float:
        D_TP, D_TN, D_PN = self._D_distances()
        return float(np.sqrt(np.clip(D_TN / max(D_PN, 1e-12), 0.0, 1.0)))

    def fit(self):
        if self.gamma is not None and self.gamma_method not in (
                "grid", "numerical"):
            self.gamma_opt_ = self.gamma
        else:
            self._select()
        self.gamma = self.gamma_opt_
        self._kernels_computed = False
        self.compute_kernels()
        self.a_ = self._solve_weights(self.gamma_opt_, None)
        self.pi_ = self._pi_kre()
        # ASVAR is provided in the PRE sense to remain comparable.
        self.asvar_ = self.asvar_plug_in(self.a_, pi=self.pi_)
        return self


# =========================================================
# 7. Weighted-estimator base
# =========================================================
class _WeightedRKHSEstimator(_BaseRKHSEstimator, _SelectionMixin):
    """
    Base for VAR, VIS, LDA, TWO, CCE.

    Fit procedure
    ---------------------------------------------
        1.  At each candidate gamma we compute a reference pi from PRE.
        2.  We score (gamma, lambda) candidates on a grid (or via numerical
            optimisation) using `self.score`, holding the reference pi fixed.
        3.  At the chosen (gamma_opt, lambda_opt) we solve for weights a and
            compute the final pi from those weights.

    pi_init
        Optional fixed pi for the weight formula C(pi).  If None (the
        default), the PRE estimate at the same gamma is used.  The score
        always uses the PRE estimate.
    """

    _supports_lambda = True

    def __init__(self,
                 X_target, X_source_positive, X_source_negative,
                 kernel="rbf", UorV="U",
                 gamma=None,
                 gamma_method="grid",
                 gamma_grid=None,
                 score="plug_in_asvar",
                 test_size=0.0,
                 fix_lambda_zero=False,
                 LOO=False,
                 random_state=None,
                 pi_init=None):
        super().__init__(X_target, X_source_positive, X_source_negative,
                         kernel=kernel, gamma=gamma, UorV=UorV)
        self.gamma_method = gamma_method
        self.gamma_grid = gamma_grid
        self.score = score
        self.test_size = test_size
        self.fix_lambda_zero = fix_lambda_zero
        self.LOO = LOO
        self.random_state = random_state
        self.pi_init = pi_init

    # ----- pi for the weight formula -----
    def _initial_pi(self) -> float:
        """
        pi used in the weight formula C(pi): pi_init if given, otherwise
        the PRE estimate at the current gamma.
        """
        if self.pi_init is not None:
            return float(self.pi_init)
        pre = PRE(self.X_target, self.X_source_positive, self.X_source_negative,
                  kernel=self.kernel, UorV=self.UorV,
                  gamma=self.gamma,
                  gamma_method="manual" if self.gamma is not None else "one_over_p")
        if self.gamma is not None:
            pre.gamma_opt_ = self.gamma
            pre.gamma = self.gamma
            pre._kernels_computed = False
            pre.compute_kernels()
            pre.a_ = pre._solve_weights(self.gamma, None)
            pre.pi_ = pre.estimate_pi_from_a(pre.a_)
            return pre.pi_
        pre.fit()
        return pre.pi_

    def _clone_extra_kwargs(self) -> dict:
        """
        Pass a user-supplied pi_init on to the internal copies made during
        (gamma, lambda) selection and in the LOO refits, so that they use
        the same pilot pi.
        """
        return {"pi_init": self.pi_init}

    # ----- subclasses override this -----
    def _solve_weights(self, gamma, lambda_):
        raise NotImplementedError

    def _N_for_lambda_grid(self, gamma):
        raise NotImplementedError

    # ----- final fit (with optional source LOO) -----
    def _final_fit(self):
        self.compute_kernels()
        a_full = self._solve_weights(self.gamma_opt_, self.lambda_opt_)
        self.a_ = a_full
        self.pi_ = self.estimate_pi_from_a(a_full)
        self.asvar_ = self.asvar_plug_in(a_full, pi=self.pi_)

        if not self.LOO:
            return

        # ----- LOO -----
        # For each source point i, refit a_{-i} on the reduced source
        # (n_source - 1 points), then evaluate the resulting test function at
        # the held-out point:
        #
        #     g_{-i}(x_i)  =  a_{-i}^T  k(x_i,  source_{-i}).
        #
        # Collect the n_+ values for positive i's and the n_- values for
        # negative i's.  Plug them into the standard ratio:
        #
        #     pi_LOO  =  ( mu_T_g  -  mu_-_LOO_g )  /  ( mu_+_LOO_g  -  mu_-_LOO_g )
        #
        # where mu_T_g uses the full-sample a (target points are not in the
        # source, so there's no LOO concept on the target side).
        #
        # No U-mode self-term correction is needed for the source means: x_i
        # is by construction NOT in the basis of a_{-i}, so g_{-i}(x_i) is
        # already free of any self-kernel contribution.
        g_pos_loo = np.empty(self.n_positive)
        g_neg_loo = np.empty(self.n_negative)
        kp = {"gamma": self.gamma_opt_}

        for i in range(self.n_source):
            if i < self.n_positive:
                pos_mask = np.ones(self.n_positive, dtype=bool)
                pos_mask[i] = False
                Xp = self.X_source_positive[pos_mask]
                Xn = self.X_source_negative
                x_i = self.X_source_positive[i:i + 1]
            else:
                j = i - self.n_positive
                neg_mask = np.ones(self.n_negative, dtype=bool)
                neg_mask[j] = False
                Xp = self.X_source_positive
                Xn = self.X_source_negative[neg_mask]
                x_i = self.X_source_negative[j:j + 1]

            tmp = self._clone_class()(
                self.X_target, Xp, Xn,
                kernel=self.kernel, gamma=self.gamma_opt_, UorV=self.UorV,
                **self._clone_extra_kwargs())
            tmp.compute_kernels()
            a_loo = tmp._solve_weights(self.gamma_opt_, self.lambda_opt_)
            g_at_xi = float((pairwise_kernels(x_i, tmp.X_source,
                                              metric=self.kernel, **kp)
                             @ a_loo)[0])
            if i < self.n_positive:
                g_pos_loo[i] = g_at_xi
            else:
                g_neg_loo[i - self.n_positive] = g_at_xi

        # ----- single pi estimate from the LOO g-values -----
        g_T_full = self.K_TS @ a_full          # target uses full-sample a
        mu_T_g = float(g_T_full.mean())
        mu_P_g = float(g_pos_loo.mean())
        mu_N_g = float(g_neg_loo.mean())
        delta = mu_P_g - mu_N_g
        if abs(delta) < 1e-12:
            pi_loo = float("nan")
        else:
            pi_loo = float(np.clip((mu_T_g - mu_N_g) / delta, 0.0, 1.0))

        # ----- ASVAR using the LOO-evaluated source variances -----
        # Target side keeps the full-sample variance estimate.
        ddof = 1 if self.UorV == "U" else 0
        sigma2_T = float(np.var(g_T_full, ddof=ddof)) if g_T_full.size > 1 else 0.0
        sigma2_P = float(np.var(g_pos_loo, ddof=ddof)) if g_pos_loo.size > 1 else 0.0
        sigma2_N = float(np.var(g_neg_loo, ddof=ddof)) if g_neg_loo.size > 1 else 0.0
        delta2 = delta ** 2 + 1e-12
        asvar_loo = (sigma2_T / self.n_target
                     + pi_loo ** 2 * sigma2_P / self.n_positive
                     + (1.0 - pi_loo) ** 2 * sigma2_N / self.n_negative) / delta2

        # ----- store -----
        self.g_pos_loo_ = g_pos_loo
        self.g_neg_loo_ = g_neg_loo
        self.pi_loo_ = pi_loo
        self.asvar_loo_ = asvar_loo
        self.pi_ = pi_loo
        self.asvar_ = asvar_loo

    def fit(self):
        """
        The procedure:  selection of (gamma, lambda) (which itself
        uses the PRE-pi as reference), followed by a single final fit at the
        chosen hyperparameters.
        """
        if self.gamma is not None and self.gamma_method not in (
                "grid", "numerical"):
            self.gamma_opt_ = self.gamma
            self.lambda_opt_ = 0.0 if self.fix_lambda_zero else \
                float(np.median(self._lambda_grid_at(self.gamma)))
            self.score_history_ = None
        else:
            self._select()
        self.gamma = self.gamma_opt_
        self._kernels_computed = False
        self._final_fit()
        return self


# =========================================================
# 8. VAR  -- full ASVAR-minimising weights
# =========================================================
class VAR(_WeightedRKHSEstimator):
    """
    g(x) = a^T k(x, source);  a* minimises plug-in ASVAR(T).
    """

    def _C_matrix(self, pi: float) -> np.ndarray:
        """C(pi) = Sigma_T / n_T + pi^2 Sigma_P / n_+ + (1-pi)^2 Sigma_N / n_-."""
        return (self.Sigma_T() / self.n_target
                + pi ** 2 * self.Sigma_P() / self.n_positive
                + (1.0 - pi) ** 2 * self.Sigma_N() / self.n_negative)

    def _solve_for_a(self, pi: float, lambda_: float) -> np.ndarray:
        C = self._C_matrix(pi)
        b = self.mu_P() - self.mu_N()
        A = C + lambda_ * np.eye(self.n_source)
        return np.linalg.solve(A, b)

    def _solve_weights(self, gamma, lambda_):
        """
        Solve for a with pi from _initial_pi (PRE estimate or pi_init).
        """
        self.compute_kernels()
        pi = self._initial_pi()
        return self._solve_for_a(pi, lambda_)

    def _N_for_lambda_grid(self, gamma):
        est = self._clone_at(gamma)
        est.compute_kernels()
        pi = est._initial_pi()
        return est._C_matrix(pi)


# =========================================================
# 9. VIS  -- only the source piece of ASVAR (Vaz, Izbicki and Stern, 2019)
# =========================================================
class VIS(VAR):
    """g(x) = a^T k(x, source);  a* minimises (pi^2 s+^2/n+ + (1-pi)^2 s-^2/n-) / delta^2."""

    def _C_matrix(self, pi: float) -> np.ndarray:
        return (pi ** 2 * self.Sigma_P() / self.n_positive
                + (1.0 - pi) ** 2 * self.Sigma_N() / self.n_negative)


# =========================================================
# 10. LDA  -- weights from kernel LDA
# =========================================================
class LDA(_WeightedRKHSEstimator):
    """
    Weights from a kernel-LDA-style generalised eigenproblem
    on the stacked source.  Lambda regularises the within-class
    scatter N.
    """

    def __init__(self, *args, score: str = "lda", **kw):
        super().__init__(*args, score=score, **kw)

    def _scatter(self):
        """Return (M, N) -- between- and within-class scatters."""
        self.compute_kernels()
        mu_p_full = self.K_PS.mean(axis=0)
        mu_n_full = self.K_NS.mean(axis=0)
        M = np.outer(mu_p_full - mu_n_full, mu_p_full - mu_n_full)
        # within-class scatter on stacked source
        Sigma_p = np.cov(self.K_PS, rowvar=False, ddof=0)
        Sigma_n = np.cov(self.K_NS, rowvar=False, ddof=0)
        N = Sigma_p + Sigma_n
        return M, N

    def _solve_weights(self, gamma, lambda_):
        M, N = self._scatter()
        A = N + lambda_ * np.eye(self.n_source)
        # solve A^{-1} M v = mu v -- only the dominant eigenvector matters
        # we use the closed form a* propto A^{-1} (mu_P - mu_N)
        b = self.mu_P() - self.mu_N()
        return np.linalg.solve(A, b)

    def _N_for_lambda_grid(self, gamma):
        _, N = self._scatter()
        return N


# =========================================================
# 11. TWO  -- two-coefficient g
# =========================================================
class TWO(_WeightedRKHSEstimator):
    """
    g(x) = w+ <phi(x), Phi(P+)> + w- <phi(x), Phi(P-)>
         = (w+ / n+) sum_{j in P+} k(x, X+_j) + (w- / n-) sum_{j in P-} k(x, X-_j).

    Scale invariance is fixed via w+ - w- = 1, so the optimisation is over
    a single scalar w+.
    """

    def _basis_matrix(self) -> np.ndarray:
        """The 2-column 'P' that maps R^2 to R^{n_source} coefficient space."""
        P = np.zeros((self.n_source, 2))
        P[:self.n_positive, 0] = 1.0 / self.n_positive
        P[self.n_positive:, 1] = 1.0 / self.n_negative
        return P

    def _C_PC(self, pi: float, P: np.ndarray) -> np.ndarray:
        return (P.T @ self.Sigma_T() @ P / self.n_target
                + pi ** 2 * P.T @ self.Sigma_P() @ P / self.n_positive
                + (1.0 - pi) ** 2 * P.T @ self.Sigma_N() @ P / self.n_negative)

    def _solve_weights(self, gamma, lambda_):
        self.compute_kernels()
        P = self._basis_matrix()
        pi = self._initial_pi()
        b = P.T @ (self.mu_P() - self.mu_N())
        C = self._C_PC(pi, P)
        # closed-form direction: w propto (C + lI)^-1 b
        w = np.linalg.solve(C + lambda_ * np.eye(2), b)
        # Impose the scale fix w+ - w- = 1.
        scale = w[0] - w[1]
        if abs(scale) < 1e-12:
            scale = 1e-12
        w = w / scale
        return P @ w

    def _N_for_lambda_grid(self, gamma):
        P = self._basis_matrix()
        pi = self._initial_pi()
        return self._C_PC(pi, P)


# =========================================================
# 12. CCE  -- class-conditional cluster basis
# =========================================================
class CCE(_WeightedRKHSEstimator):
    """
    Like TWO, but each class is split into clusters obtained by plain
    k-means in input space:

        g(x) = sum_a w_a+ <phi(x), Phi(C_a+)> + sum_b w_b- <phi(x), Phi(C_b-)>.
    """

    def __init__(self, *args, c_plus: int = 2, c_minus: int = 2,
                 cluster_random_state: int | None = None, **kw):
        super().__init__(*args, **kw)
        self.c_plus = int(c_plus)
        self.c_minus = int(c_minus)
        self.cluster_random_state = cluster_random_state
        self._cluster_labels_pos = None
        self._cluster_labels_neg = None

    def _clone_extra_kwargs(self):
        return {"c_plus": self.c_plus,
                "c_minus": self.c_minus,
                "cluster_random_state": self.cluster_random_state,
                "pi_init": self.pi_init}

    def _cluster(self):
        if self._cluster_labels_pos is not None:
            return
        rng = self.cluster_random_state if self.cluster_random_state is not None \
            else self.random_state
        cp = max(1, min(self.c_plus, self.n_positive))
        cn = max(1, min(self.c_minus, self.n_negative))
        if cp == 1:
            self._cluster_labels_pos = np.zeros(self.n_positive, dtype=int)
        else:
            self._cluster_labels_pos = KMeans(
                n_clusters=cp, n_init=10, random_state=rng
            ).fit_predict(self.X_source_positive)
        if cn == 1:
            self._cluster_labels_neg = np.zeros(self.n_negative, dtype=int)
        else:
            self._cluster_labels_neg = KMeans(
                n_clusters=cn, n_init=10, random_state=rng
            ).fit_predict(self.X_source_negative)
        # squash holes (KMeans may produce <c clusters)
        self.c_plus_eff = int(self._cluster_labels_pos.max() + 1)
        self.c_minus_eff = int(self._cluster_labels_neg.max() + 1)

    def _basis_matrix(self) -> np.ndarray:
        """(n_source, c_plus_eff + c_minus_eff) cluster-indicator matrix."""
        self._cluster()
        cp, cn = self.c_plus_eff, self.c_minus_eff
        P = np.zeros((self.n_source, cp + cn))
        for a in range(cp):
            idx = np.where(self._cluster_labels_pos == a)[0]
            if idx.size:
                P[idx, a] = 1.0 / idx.size
        for b in range(cn):
            idx = np.where(self._cluster_labels_neg == b)[0]
            if idx.size:
                P[self.n_positive + idx, cp + b] = 1.0 / idx.size
        return P

    def _C_PC(self, pi: float, P: np.ndarray) -> np.ndarray:
        return (P.T @ self.Sigma_T() @ P / self.n_target
                + pi ** 2 * P.T @ self.Sigma_P() @ P / self.n_positive
                + (1.0 - pi) ** 2 * P.T @ self.Sigma_N() @ P / self.n_negative)

    def _solve_weights(self, gamma, lambda_):
        self.compute_kernels()
        P = self._basis_matrix()
        pi = self._initial_pi()
        b = P.T @ (self.mu_P() - self.mu_N())
        L = P.shape[1]
        C = self._C_PC(pi, P)
        w = np.linalg.solve(C + lambda_ * np.eye(L), b)
        return P @ w

    def _N_for_lambda_grid(self, gamma):
        P = self._basis_matrix()
        pi = self._initial_pi()
        return self._C_PC(pi, P)


# =========================================================
# Public registry
# =========================================================
ESTIMATORS = {
    "PRE": PRE, "KRE": KRE,
    "VAR": VAR, "VIS": VIS, "LDA": LDA,
    "TWO": TWO, "CCE": CCE,
}
