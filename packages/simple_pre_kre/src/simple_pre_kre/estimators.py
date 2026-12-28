"""
Simple projection (PRE) and kernel ratio (KRE) estimators of the target
prior under label shift, together with plug-in estimates of their
asymptotic variance.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import pdist
from sklearn.metrics.pairwise import pairwise_kernels

__all__ = ["RKHSEstimator", "RKHSGammaEstimator", "GAMMA_QUANTILES"]

#: Quantile orders used to build the bandwidth grid (manuscript, footnote 1).
GAMMA_QUANTILES = np.array([0.01, 0.015, 0.02, 0.025, 0.05, 0.1, 0.2, 0.25,
                            0.5, 0.75, 0.9, 0.95, 0.99])


# ============================================================
# U-statistic helpers
# ============================================================
def U_X_X(K_X_X):
    """One-sample U-statistic of order two, Eq. (5): mean of off-diagonal entries."""
    n = K_X_X.shape[0]
    return (np.sum(K_X_X) - np.sum(np.diag(K_X_X))) / (n * (n - 1))


def U_X_Y(K_X_Y):
    """Two-sample U-statistic (plain mean); also the V-statistic for K_X_X."""
    return np.mean(K_X_Y)


def E_K_X1_X2_K_X1_X3(K_X_X):
    """U-statistic estimate of E[K(X1, X2) K(X1, X3)], X1, X2, X3 iid."""
    n = K_X_X.shape[0]
    K = K_X_X.copy()
    np.fill_diagonal(K, 0)
    s = np.sum(np.sum(K, axis=1) ** 2 - np.sum(K ** 2, axis=1))
    return s / (n * (n - 1) * (n - 2))


def E_K_X1_Y1_K_X1_Y2(K_X_Y):
    """U-statistic estimate of E[K(X1, Y1) K(X1, Y2)]."""
    n_X, n_Y = K_X_Y.shape
    s = np.sum(np.sum(K_X_Y, axis=1) ** 2 - np.sum(K_X_Y ** 2, axis=1))
    return s / (n_X * n_Y * (n_Y - 1))


def E_K_X1_Y1_K_X1_Z1(K_X_Y, K_X_Z):
    """U-statistic estimate of E[K(X1, Y1) K(X1, Z1)]."""
    n_X, n_Y = K_X_Y.shape
    n_Z = K_X_Z.shape[1]
    s = np.sum(np.sum(K_X_Y, axis=1) * np.sum(K_X_Z, axis=1))
    return s / (n_X * n_Y * n_Z)


def E_K_X1_X2_K_X1_Y1(K_X_X, K_X_Y):
    """U-statistic estimate of E[K(X1, X2) K(X1, Y1)]."""
    n_X, n_Y = K_X_Y.shape
    K = K_X_X.copy()
    np.fill_diagonal(K, 0)
    s = np.sum(np.sum(K_X_Y, axis=1) * np.sum(K, axis=1))
    return s / (n_X * n_Y * (n_X - 1))


# ============================================================
# Estimator for a fixed kernel
# ============================================================
class RKHSEstimator:
    """
    PRE and KRE estimators of the target prior for a fixed kernel.

    Parameters
    ----------
    X_target, X_source_positive, X_source_negative : array of shape (n, p)
        Target (unlabelled) sample and the positive / negative source samples.
    UorV_statistic : {'U', 'V'}
        Estimate K_{P,P} by the U-statistic (Eq. 5) or the V-statistic
        (Section 2.5).  Cross terms K_{P,Q} are always plain means.
    kernel : str
        Any metric accepted by ``sklearn.metrics.pairwise.pairwise_kernels``,
        e.g. ``'rbf'`` or ``'laplacian'``.
    kernel_params : dict
        Passed to ``pairwise_kernels``, e.g. ``{'gamma': 0.2}``.

    Main attributes (after the corresponding method is called)
    ----------------------------------------------------------
    pi_pr, pi_kr      : PRE (Eq. 8) and KRE (Eq. 10), truncated to [0, 1].
    var_plug_in       : estimate of the asymptotic variance
                        (lambda' tau' + lambda+ tau+ + lambda- tau-) / Delta^2
                        of (pi_hat - pi') / sqrt(r_n)  (Theorem 5, Section 4).
    var_plug_in_n     : var_plug_in * r_n, i.e. the approximate variance of pi_hat.
    """

    def __init__(self, X_target, X_source_positive, X_source_negative,
                 UorV_statistic="U", kernel="rbf", kernel_params=None):
        if UorV_statistic not in ("U", "V"):
            raise ValueError("UorV_statistic must be 'U' or 'V'")
        self.X_target = np.asarray(X_target)
        self.X_source_positive = np.asarray(X_source_positive)
        self.X_source_negative = np.asarray(X_source_negative)

        self.kernel = kernel
        self.kernel_params = {} if kernel_params is None else dict(kernel_params)
        self.UorV_statistic = UorV_statistic

        self.n_target = self.X_target.shape[0]
        self.n_source_positive = self.X_source_positive.shape[0]
        self.n_source_negative = self.X_source_negative.shape[0]
        self.n_source = self.n_source_positive + self.n_source_negative

        self.pi_kr = None
        self.pi_pr = None

        self._is_K_computed = False
        self._is_U_computed = False
        self._is_D_computed = False
        self._is_K2_computed = False

        self.compute_lambdas()

    # ----- kernel matrices, U-statistics and discrepancies -----
    def _k(self, A, B):
        return pairwise_kernels(A, B, metric=self.kernel, **self.kernel_params)

    def compute_K(self):
        T, P, N = self.X_target, self.X_source_positive, self.X_source_negative
        self.K_target_target = self._k(T, T)
        self.K_source_positive_source_positive = self._k(P, P)
        self.K_source_negative_source_negative = self._k(N, N)
        self.K_target_source_positive = self._k(T, P)
        self.K_target_source_negative = self._k(T, N)
        self.K_source_positive_source_negative = self._k(P, N)
        self._is_K_computed = True

    def compute_U(self):
        same = U_X_X if self.UorV_statistic == "U" else U_X_Y
        self.U_target_target = same(self.K_target_target)
        self.U_source_positive_source_positive = same(self.K_source_positive_source_positive)
        self.U_source_negative_source_negative = same(self.K_source_negative_source_negative)

        self.U_target_source_positive = U_X_Y(self.K_target_source_positive)
        self.U_target_source_negative = U_X_Y(self.K_target_source_negative)
        self.U_source_positive_source_negative = U_X_Y(self.K_source_positive_source_negative)
        self._is_U_computed = True

    def compute_D(self):
        """Discrepancy estimates Delta_{P,Q} (Eq. 6, without the max(., 0))."""
        self.D_target_source_positive = (self.U_target_target
                                         - 2 * self.U_target_source_positive
                                         + self.U_source_positive_source_positive)
        self.D_target_source_negative = (self.U_target_target
                                         - 2 * self.U_target_source_negative
                                         + self.U_source_negative_source_negative)
        self.D_source_positive_source_negative = (self.U_source_positive_source_positive
                                                  - 2 * self.U_source_positive_source_negative
                                                  + self.U_source_negative_source_negative)
        self._is_D_computed = True

    def compute_K_U_D(self):
        if not self._is_K_computed:
            self.compute_K()
        if not self._is_U_computed:
            self.compute_U()
        if not self._is_D_computed:
            self.compute_D()

    def compute_lambdas(self):
        """Penultimate versions of lambda', lambda+, lambda- in Eq. (14)."""
        self.r_n = 1 / self.n_target + 1 / self.n_source_positive + 1 / self.n_source_negative
        r_n_inv = 1 / self.r_n
        self.lambda_target = r_n_inv / self.n_target
        self.lambda_source_positive = r_n_inv / self.n_source_positive
        self.lambda_source_negative = r_n_inv / self.n_source_negative

    # ----- point estimators -----
    def estimate_pi_kr(self):
        """Kernel ratio estimator KRE, Eq. (10), truncated to [0, 1]."""
        self.compute_K_U_D()
        self.pi_kr = np.sqrt(np.clip(self.D_target_source_negative
                                     / self.D_source_positive_source_negative, 0, 1))
        return self.pi_kr

    def estimate_pi_pr(self):
        """Projection estimator PRE, Eq. (8), truncated to [0, 1]."""
        self.compute_K_U_D()
        self.pi_pr = np.clip(((self.D_target_source_negative - self.D_target_source_positive)
                              / self.D_source_positive_source_negative + 1) / 2, 0, 1)
        return self.pi_pr

    # ----- asymptotic variance: plug-in estimator -----
    def compute_tau_plug_in(self):
        """
        tau' = var of hat Phi_{+-}(X'_i),  tau+ = var of hat Phi_{'-}(X+_i),
        tau- = var of hat Phi_{'+}(X-_i)   (Section 4, after Proposition 15).
        """
        self.compute_K_U_D()
        self.tau_target_plug_in = np.var(
            np.mean(self.K_target_source_positive, axis=1)
            - np.mean(self.K_target_source_negative, axis=1), ddof=1)
        self.tau_positive_plug_in = np.var(
            np.mean(self.K_target_source_positive, axis=0)
            - np.mean(self.K_source_positive_source_negative, axis=1), ddof=1)
        self.tau_negative_plug_in = np.var(
            np.mean(self.K_target_source_negative, axis=0)
            - np.mean(self.K_source_positive_source_negative, axis=0), ddof=1)

    def estimate_variance_plug_in(self):
        self.compute_tau_plug_in()
        nominator = (self.lambda_target * self.tau_target_plug_in
                     + self.lambda_source_positive * self.tau_positive_plug_in
                     + self.lambda_source_negative * self.tau_negative_plug_in)
        denominator = self.D_source_positive_source_negative ** 2
        self.var_plug_in = nominator / denominator
        self.var_plug_in_n = self.var_plug_in * self.r_n
        return self.var_plug_in_n

    # ----- variant: tau+ and tau- through the pi'-formula -----
    def compute_tau_plug_in_formula_with_pi(self, pi_target):
        """tau+ = pi'^2 var hat Phi_{+-}(X+),  tau- = (1-pi')^2 var hat Phi_{+-}(X-)  (Eq. 17)."""
        self.compute_K_U_D()
        self.tau_target_plug_in_formula_with_pi = np.var(
            np.mean(self.K_target_source_positive, axis=1)
            - np.mean(self.K_target_source_negative, axis=1), ddof=1)
        self.tau_positive_plug_in_formula_with_pi = pi_target ** 2 * np.var(
            np.mean(self.K_source_positive_source_positive, axis=0)
            - np.mean(self.K_source_positive_source_negative, axis=1), ddof=1)
        self.tau_negative_plug_in_formula_with_pi = (1 - pi_target) ** 2 * np.var(
            np.mean(self.K_source_positive_source_negative, axis=0)
            - np.mean(self.K_source_negative_source_negative, axis=0), ddof=1)

    def estimate_variance_plug_in_with_pi(self, pi_target):
        self.compute_tau_plug_in_formula_with_pi(pi_target)
        nominator = (self.lambda_target * self.tau_target_plug_in_formula_with_pi
                     + self.lambda_source_positive * self.tau_positive_plug_in_formula_with_pi
                     + self.lambda_source_negative * self.tau_negative_plug_in_formula_with_pi)
        denominator = self.D_source_positive_source_negative ** 2
        self.var_plug_in_with_pi = nominator / denominator
        self.var_plug_in_n_with_pi = self.var_plug_in_with_pi * self.r_n
        return self.var_plug_in_n_with_pi

    # ----- variant: tau's as U-statistics of order <= 3 (cf. Lemma 13) -----
    def compute_K2(self):
        Ktt = self.K_target_target
        Kpp = self.K_source_positive_source_positive
        Knn = self.K_source_negative_source_negative
        Ktp = self.K_target_source_positive
        Ktn = self.K_target_source_negative
        Kpn = self.K_source_positive_source_negative

        self.E2_K_target_at_target = E_K_X1_X2_K_X1_X3(Ktt)
        self.E2_K_source_positive_at_source_positive = E_K_X1_X2_K_X1_X3(Kpp)
        self.E2_K_source_negative_at_source_negative = E_K_X1_X2_K_X1_X3(Knn)

        self.E2_K_source_negative_at_target = E_K_X1_Y1_K_X1_Y2(Ktn)
        self.E2_K_source_positive_at_target = E_K_X1_Y1_K_X1_Y2(Ktp)
        self.E2_K_target_at_source_negative = E_K_X1_Y1_K_X1_Y2(Ktn.T)
        self.E2_K_target_at_source_positive = E_K_X1_Y1_K_X1_Y2(Ktp.T)
        self.E2_K_source_negative_at_positive = E_K_X1_Y1_K_X1_Y2(Kpn)
        self.E2_K_source_positive_at_negative = E_K_X1_Y1_K_X1_Y2(Kpn.T)

        self.E_K_target_K_source_negative_at_target = E_K_X1_X2_K_X1_Y1(Ktt, Ktn)
        self.E_K_source_positive_K_source_negative_at_source_positive = E_K_X1_X2_K_X1_Y1(Kpp, Kpn)
        self.E_K_source_positive_K_source_negative_at_source_negative = E_K_X1_X2_K_X1_Y1(Knn, Kpn.T)

        self.E_K_target_K_source_positive_at_source_negative = E_K_X1_Y1_K_X1_Z1(Kpn.T, Ktn.T)
        self.E_K_target_K_source_negative_at_source_positive = E_K_X1_Y1_K_X1_Z1(Kpn, Ktp.T)
        self.E_K_source_positive_K_source_negative_at_target = E_K_X1_Y1_K_X1_Z1(Ktn, Ktp)
        self._is_K2_computed = True

    def compute_tau_explicit(self):
        self.compute_K_U_D()
        if not self._is_K2_computed:
            self.compute_K2()
        Utp, Utn, Upn = (self.U_target_source_positive, self.U_target_source_negative,
                         self.U_source_positive_source_negative)

        self.tau_target_explicit = (
            (self.E2_K_source_positive_at_target - Utp ** 2)
            - 2 * (self.E_K_source_positive_K_source_negative_at_target - Utp * Utn)
            + (self.E2_K_source_negative_at_target - Utn ** 2))
        self.tau_positive_explicit = (
            (self.E2_K_target_at_source_positive - Utp ** 2)
            - 2 * (self.E_K_target_K_source_negative_at_source_positive - Utp * Upn)
            + (self.E2_K_source_negative_at_positive - Upn ** 2))
        self.tau_negative_explicit = (
            (self.E2_K_source_positive_at_negative - Upn ** 2)
            - 2 * (self.E_K_target_K_source_positive_at_source_negative - Upn * Utn)
            + (self.E2_K_target_at_source_negative - Utn ** 2))

    def estimate_variance_explicit(self):
        self.compute_tau_explicit()
        nominator = (self.lambda_target * self.tau_target_explicit
                     + self.lambda_source_positive * self.tau_positive_explicit
                     + self.lambda_source_negative * self.tau_negative_explicit)
        denominator = self.D_source_positive_source_negative ** 2
        self.var_explicit = nominator / denominator
        self.var_explicit_n = self.var_explicit * self.r_n
        return self.var_explicit_n

    def compute_basic_simulations(self):
        """PRE, KRE and the plug-in variance in one call."""
        self.estimate_pi_kr()
        self.estimate_pi_pr()
        self.estimate_variance_plug_in()


# ============================================================
# Estimator with data-driven choice of the kernel parameter gamma
# ============================================================
class RKHSGammaEstimator(RKHSEstimator):
    """
    PRE / KRE with the kernel parameter gamma chosen from the data.

    Parameters
    ----------
    kernel : {'rbf', 'laplacian'}
    how : str
        'one_over_p'    : gamma = 1/p.
        'grid'          : gamma minimising the plug-in asymptotic variance
                          (``var_plug_in_n``) over the quantile grid
                          (GRID-EST.VAR in Section 6.1).
        'numerical'     : the same criterion minimised numerically
                          (L-BFGS-B, started at 1/p) within the grid range.
        'bootstrap_var' : gamma minimising the bootstrap variance of pi_hat.
        'bootstrap_mse' : gamma minimising the bootstrap MSE around pi_hat.
        'distance'      : gamma minimising the RKHS distance between the
                          target embedding and the fitted mixture.
    estimator : {'pr', 'kr'}
        Which estimator is reported in ``self.pi``.
    B : int
        Number of bootstrap replicates for the bootstrap criteria.
    random_state : int, Generator or None
        Seeds the subsampling of the gamma grid (only used when there are
        more than 500 source points) and the bootstrap.

    The gamma grid consists of the quantiles (orders ``GAMMA_QUANTILES``)
    of the reciprocals of the squared pairwise distances (rbf) or of the
    distances (laplacian) within the stacked source sample.
    """

    def __init__(self, X_target, X_source_positive, X_source_negative,
                 kernel="rbf", how="one_over_p", estimator="pr",
                 UorV_statistic="U", B=100, random_state=None):
        if estimator not in ("pr", "kr"):
            raise ValueError("estimator must be 'pr' or 'kr'")
        self.X_target = np.asarray(X_target)
        self.X_source_positive = np.asarray(X_source_positive)
        self.X_source_negative = np.asarray(X_source_negative)
        self.p = self.X_target.shape[1]
        self.kernel = kernel
        self.estimator = estimator
        self.UorV_statistic = UorV_statistic
        self.B = B
        self._rng = np.random.default_rng(random_state)
        self.opt_values = None

        selectors = {
            "one_over_p": lambda: 1 / self.p,
            "numerical": self._get_gamma_numerical,
            "grid": self._get_gamma_grid,
            "bootstrap_var": self._get_gamma_bootstrap_var,
            "bootstrap_mse": self._get_gamma_bootstrap_mse,
            "distance": self._get_gamma_distance,
        }
        if how not in selectors:
            raise ValueError(f"unknown how='{how}'")
        self.gamma_opt = selectors[how]()

        super().__init__(self.X_target, self.X_source_positive, self.X_source_negative,
                         UorV_statistic=UorV_statistic, kernel=kernel,
                         kernel_params={"gamma": self.gamma_opt})

        self.pi = self.estimate_pi_kr() if estimator == "kr" else self.estimate_pi_pr()

    # ----- helpers -----
    def _model(self, gamma, X_T=None, X_P=None, X_N=None):
        return RKHSEstimator(self.X_target if X_T is None else X_T,
                             self.X_source_positive if X_P is None else X_P,
                             self.X_source_negative if X_N is None else X_N,
                             kernel=self.kernel, kernel_params={"gamma": gamma},
                             UorV_statistic=self.UorV_statistic)

    def _pi_of(self, mod):
        return mod.estimate_pi_kr() if self.estimator == "kr" else mod.estimate_pi_pr()

    def _get_gamma_quantiles(self):
        X = np.vstack((self.X_source_positive, self.X_source_negative))
        if X.shape[0] > 500:
            X = X[self._rng.choice(X.shape[0], size=500, replace=False)]
        if self.kernel == "rbf":
            d = pdist(X) ** 2
        elif self.kernel == "laplacian":
            d = pdist(X)
        else:
            raise ValueError("gamma selection supports kernel='rbf' or 'laplacian'")
        d = d[d > 0]
        gamma_seq = np.quantile(1 / d, GAMMA_QUANTILES)
        return gamma_seq[gamma_seq > 0]

    def _bootstrap_samples(self):
        for _ in range(self.B):
            iP = self._rng.choice(self.X_source_positive.shape[0], self.X_source_positive.shape[0])
            iN = self._rng.choice(self.X_source_negative.shape[0], self.X_source_negative.shape[0])
            iT = self._rng.choice(self.X_target.shape[0], self.X_target.shape[0])
            yield self.X_target[iT], self.X_source_positive[iP], self.X_source_negative[iN]

    def _store(self, gamma_seq, values):
        self.opt_values = {"gamma": gamma_seq, "values": values}
        return gamma_seq[np.argmin(values)]

    # ----- selection criteria -----
    def _estimator_asymptotic_variance_gamma(self, gamma):
        gamma = float(np.ravel(gamma)[0])
        return self._model(gamma).estimate_variance_plug_in()

    def _get_gamma_numerical(self):
        gamma_seq = self._get_gamma_quantiles()
        res = minimize(self._estimator_asymptotic_variance_gamma, x0=1 / self.p,
                       bounds=[(np.min(gamma_seq), np.max(gamma_seq))], tol=1e-10)
        return res["x"][0]

    def _get_gamma_grid(self):
        gamma_seq = self._get_gamma_quantiles()
        values = np.array([self._estimator_asymptotic_variance_gamma(g) for g in gamma_seq])
        return self._store(gamma_seq, values)

    def _get_gamma_bootstrap_var(self):
        gamma_seq = self._get_gamma_quantiles()
        pis = np.zeros((self.B, gamma_seq.shape[0]))
        for b, (XT, XP, XN) in enumerate(self._bootstrap_samples()):
            for j, g in enumerate(gamma_seq):
                pis[b, j] = self._pi_of(self._model(g, XT, XP, XN))
        return self._store(gamma_seq, np.var(pis, axis=0, ddof=1))

    def _get_gamma_bootstrap_mse(self):
        gamma_seq = self._get_gamma_quantiles()
        pis = np.zeros((self.B, gamma_seq.shape[0]))
        for b, (XT, XP, XN) in enumerate(self._bootstrap_samples()):
            for j, g in enumerate(gamma_seq):
                pis[b, j] = self._pi_of(self._model(g, XT, XP, XN))
        pi_full = np.array([self._pi_of(self._model(g)) for g in gamma_seq])
        return self._store(gamma_seq, np.mean((pis - pi_full) ** 2, axis=0))

    def _get_gamma_distance(self):
        gamma_seq = self._get_gamma_quantiles()
        values = np.zeros(gamma_seq.shape[0])
        for j, g in enumerate(gamma_seq):
            mod = self._model(g)
            pi = self._pi_of(mod)
            values[j] = ((1 - pi) * mod.D_target_source_negative
                         + pi * (pi - 1) * mod.D_source_positive_source_negative
                         + pi * mod.D_target_source_positive)
        return self._store(gamma_seq, values)
