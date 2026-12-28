"""
Synthetic models M1-M5 of Section 6.1 (case-control sampling, p = 5).

    M1: P+ = N(0, I),  P- = N(1, I)
    M2: P+ = N(0, I),  P- = N(0.5 * 1, I)
    M3: P+ = N(0, I),  P- = N(1, AR(0.5))
    M4: P+ = N(0, I),  P- = N(1, AR(-0.5))
    M5: P+ = N(0, AR(0.8)),  P- = N(1, MA(0.8))

Ported from ``rkhs_claude/simulations_stage_2/generation.py`` and
``simulation_scenarios.py`` (scenarios ``M1_nok`` ... ``M5_nok``).  The
random number generation is kept identical, so a given seed gives the
same sample as the original code.
"""

import numpy as np
import scipy.linalg

#: Each sample is drawn as the first n rows of an N_MAX-row draw (as in the original code).
N_MAX = 5000

PI_SOURCE_GRID = [0.1, 0.3, 0.5, 0.7, 0.9]
PI_TARGET_GRID = [0.1, 0.3, 0.5, 0.7, 0.9]
N_SOURCE = 300
N_TARGET = 300
P = 5


def AR1(p, rho):
    """AR(1) covariance: Sigma_ij = rho^|i-j|."""
    return scipy.linalg.toeplitz(rho ** np.arange(p))


def MA1(p, rho):
    """MA(1) covariance: Sigma_ii = 1 + rho^2, Sigma_ij = rho if |i-j| = 1."""
    return ((1 + rho ** 2) * np.eye(p)
            + rho * (np.eye(p, k=1) + np.eye(p, k=-1)))


def model_parameters(model, p=P):
    """Return (mu_plus, Sigma_plus, mu_minus, Sigma_minus) for model 'M1'..'M5'."""
    zero, one, eye = np.zeros(p), np.ones(p), np.eye(p)
    if model == "M1":
        return zero, eye, one, eye
    if model == "M2":
        return zero, eye, 0.5 * one, eye
    if model == "M3":
        return zero, eye, one, AR1(p, 0.5)
    if model == "M4":
        return zero, eye, one, AR1(p, -0.5)
    if model == "M5":
        return zero, AR1(p, 0.8), one, MA1(p, 0.8)
    raise ValueError(f"unknown model '{model}'")


MODELS = ["M1", "M2", "M3", "M4", "M5"]


def split_source(n_source, pi_source):
    """n+ = round(pi * n_source), n- = n_source - n+ (each at least 1)."""
    n_plus = int(round(pi_source * n_source))
    n_plus = max(1, min(n_source - 1, n_plus))
    return n_plus, n_source - n_plus


def generate_sample(model, n_plus, n_minus, n_target, pi_target, seed, p=P):
    """
    Draw X+ (n_plus), X- (n_minus) and the target sample (n_target, with
    Binomial(n_target, pi_target) positives).  Returns (X_plus, X_minus, X_target).
    """
    mu_p, S_p, mu_m, S_m = model_parameters(model, p)
    np.random.seed(int(seed))
    n_target_plus = np.random.binomial(n=n_target, p=pi_target)
    n_target_minus = n_target - n_target_plus
    draw = np.random.multivariate_normal
    X_plus = draw(mean=mu_p, cov=S_p, size=N_MAX)[:n_plus]
    X_minus = draw(mean=mu_m, cov=S_m, size=N_MAX)[:n_minus]
    X_target_plus = draw(mean=mu_p, cov=S_p, size=N_MAX)[:n_target_plus]
    X_target_minus = draw(mean=mu_m, cov=S_m, size=N_MAX)[:n_target_minus]
    return X_plus, X_minus, np.vstack((X_target_plus, X_target_minus))
