"""
Synthetic experiment of Section 6.1 (Figures 1, 2, 5-8).

For each model M1-M5, each (pi, pi') in {0.1, 0.3, 0.5, 0.7, 0.9}^2 and
each replication, a case-control sample with n_source = 300 (n+ = round(300 pi))
and n' = 300 is drawn and all estimators in experiments/methods.py are fitted.

Output: one file per model, ``<out>/<model>.npz``, containing

    pi_hat[i_pi_source, i_pi_target, 0, rep, method]   estimates
    failed[...]                                         True if the fit raised
    pi_source_grid, pi_target_grid, x_values (=[300]), method_names,
    n_regime (='no_vary'), sim_scenario (=model)

This is the layout of the original result files.  Seeds are those of the
original runner, so the stored results are reproduced exactly.  Runs resume
from an existing file: cells that are already filled are skipped.

Usage (from the repository root):

    python -m experiments.synthetic.run_synthetic --workers 8
    python -m experiments.synthetic.run_synthetic --models M1 --n-reps 5
    python -m experiments.synthetic.run_synthetic --smoke
"""

import os

# One BLAS thread per process (set before numpy is imported).
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from experiments.methods import METHOD_NAMES, METHODS
from experiments.synthetic import models as M

N_REPS = 100


def cell_seed(i_s, i_t, rep, k=0):
    """Seed of one (pi, pi', n-level, replication) sample, as in the original runner."""
    return int(1_000_003 * (i_s + 1) + 7_919 * (i_t + 1) + 101 * (k + 1) + rep + 1)


def fit_one(name, X_T, X_P, X_N, random_state):
    """Return (pi_hat, failed)."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            est = METHODS[name](X_T, X_P, X_N, random_state=random_state).fit()
        return float(est.pi_), False
    except Exception:
        return float("nan"), True


def run_pi_cell(model, i_s, i_t, n_reps, method_names, pi_hat, failed):
    """Fill pi_hat[rep, method] for one (pi, pi') cell; skip filled replications."""
    pi_s, pi_t = M.PI_SOURCE_GRID[i_s], M.PI_TARGET_GRID[i_t]
    n_plus, n_minus = M.split_source(M.N_SOURCE, pi_s)
    for rep in range(n_reps):
        if not np.isnan(pi_hat[rep]).any():
            continue
        seed = cell_seed(i_s, i_t, rep)
        X_P, X_N, X_T = M.generate_sample(model, n_plus, n_minus, M.N_TARGET, pi_t, seed)
        for m_idx, name in enumerate(method_names):
            # the estimator seed depends on the method's position in METHOD_NAMES
            pi_hat[rep, m_idx], failed[rep, m_idx] = fit_one(
                name, X_T, X_P, X_N, random_state=seed + METHOD_NAMES.index(name))
    return i_s, i_t, pi_hat, failed


def save(path, model, pi_hat, failed, method_names):
    np.savez(path, pi_hat=pi_hat, failed=failed,
             pi_source_grid=np.array(M.PI_SOURCE_GRID),
             pi_target_grid=np.array(M.PI_TARGET_GRID),
             x_values=np.array([M.N_TARGET]),
             method_names=np.array(method_names),
             n_regime="no_vary", sim_scenario=model)


def run_model(model, out_dir, n_reps=N_REPS, method_names=None, workers=1, verbose=True):
    method_names = list(method_names or METHOD_NAMES)
    path = os.path.join(out_dir, f"{model}.npz")
    shape = (len(M.PI_SOURCE_GRID), len(M.PI_TARGET_GRID), 1, n_reps, len(method_names))
    pi_hat = np.full(shape, np.nan)
    failed = np.zeros(shape, dtype=bool)
    if os.path.exists(path):
        old = np.load(path)
        if old["pi_hat"].shape == shape and list(old["method_names"]) == method_names:
            pi_hat, failed = old["pi_hat"].copy(), old["failed"].copy()
        elif verbose:
            print(f"  {path}: different design, starting afresh")

    cells = [(i_s, i_t) for i_s in range(shape[0]) for i_t in range(shape[1])]
    t0 = time.time()

    def absorb(i_s, i_t, slab_pi, slab_failed, n_done):
        pi_hat[i_s, i_t, 0], failed[i_s, i_t, 0] = slab_pi, slab_failed
        save(path, model, pi_hat, failed, method_names)
        if verbose:
            print(f"  [{model}] cell {n_done}/{len(cells)}  "
                  f"pi={M.PI_SOURCE_GRID[i_s]} pi'={M.PI_TARGET_GRID[i_t]}  "
                  f"{time.time() - t0:.0f}s", flush=True)

    args = [(model, i_s, i_t, n_reps, method_names,
             pi_hat[i_s, i_t, 0].copy(), failed[i_s, i_t, 0].copy()) for i_s, i_t in cells]
    if workers <= 1:
        for n, a in enumerate(args, 1):
            absorb(*run_pi_cell(*a), n)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(run_pi_cell, *a) for a in args]
            for n, fut in enumerate(as_completed(futures), 1):
                absorb(*fut.result(), n)
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--models", nargs="+", default=M.MODELS, choices=M.MODELS)
    p.add_argument("--n-reps", type=int, default=N_REPS)
    p.add_argument("--methods", nargs="+", default=None, choices=METHOD_NAMES,
                   help="subset of methods (default: all 20)")
    p.add_argument("--out", default=os.path.join("results", "synthetic"))
    p.add_argument("--workers", type=int, default=1,
                   help="parallel processes over the 25 (pi, pi') cells")
    p.add_argument("--smoke", action="store_true",
                   help="quick check: M1, 1 replication, PRE/KRE/TWO only")
    a = p.parse_args()
    if a.smoke:
        a.models, a.n_reps = ["M1"], 1
        a.methods = ["PRE_U_grid", "KRE_U_grid", "TWO_grid_lam0"]
        a.out = os.path.join(a.out, "smoke")
    os.makedirs(a.out, exist_ok=True)
    for model in a.models:
        print("wrote", run_model(model, a.out, a.n_reps, a.methods, a.workers))


if __name__ == "__main__":
    main()
