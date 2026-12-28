"""
CIFAR-10 experiment of Section 6.2 (Figures 3 and 4).

For each task (easy, difficult, groups), pi' in {0.25, 0.75} and
n_source in {100, 200, ..., 1000}: draw source samples with
n+ = round(0.5 n_source), n- = n_source - n+, and a target sample of size
300; standardise the three samples jointly; fit each estimator and record
pi_hat and the fitting time.  25 replications.

Output: ``<out>/CIFAR_vary_n.csv`` with one row per
(task, pi', n_source, rep, method) and columns
    dataset, scenario, method, pi_source, pi_target, pi_target_hat,
    n_source, n_target, seed, rep, pi_hat, time_s, failed
(the layout of the original result file).

Run make_embeddings.py first (or copy the feature files into data/cifar).

Usage (from the repository root):
    python -m experiments.cifar.run_cifar --workers 8                    # all 20 methods
    python -m experiments.cifar.run_cifar --methods manuscript           # the 7 in Figs 3-4
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import hashlib
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product

import pandas as pd

from experiments.cifar.sampling import CIFAR_TASKS, draw_sample, load_features, standardise_jointly
from experiments.methods import CIFAR_METHODS, METHOD_NAMES, METHODS

TASKS = ["easy", "difficult", "groups"]
PI_SOURCE = 0.5
PI_TARGETS = [0.25, 0.75]
N_SOURCE_VALUES = list(range(100, 1001, 100))
N_TARGET = 300
N_REPS = 25


def sample_seed(dataset, task, pi_s, pi_t, n_source, rep):
    """Seed of one sample, as in the original runner (stable across processes)."""
    key = f"{dataset}|{task}|{pi_s}|{pi_t}|{n_source}|{rep}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "big") % (2 ** 31 - 1)


def method_seed(seed, name):
    """
    Seed of an estimator.  The original runner used Python's salted str hash
    here, which differs between runs; this deterministic version replaces it.
    """
    return seed + METHOD_NAMES.index(name)


def run_cell(job):
    (dataset, task, pi_t, n_source, n_reps, method_names, emb_path, lab_path) = job
    X, y = load_features(emb_path, lab_path)
    n_plus = int(round(PI_SOURCE * n_source))
    n_minus = n_source - n_plus
    rows = []
    for rep in range(n_reps):
        seed = sample_seed(dataset, task, PI_SOURCE, pi_t, n_source, rep)
        P, N, T, pi_t_hat = draw_sample(X, y, n_plus=n_plus, n_minus=n_minus,
                                        n_target=N_TARGET, pi_target=pi_t, seed=seed,
                                        **CIFAR_TASKS[task])
        P, N, T = standardise_jointly(P, N, T)
        for name in method_names:
            t0 = time.perf_counter()
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    pi_hat = float(METHODS[name](T, P, N, random_state=method_seed(seed, name)).fit().pi_)
                elapsed, failed = time.perf_counter() - t0, False
            except Exception:
                pi_hat, elapsed, failed = float("nan"), float("nan"), True
            rows.append(dict(dataset=dataset, scenario=task, method=name,
                             pi_source=PI_SOURCE, pi_target=pi_t, pi_target_hat=pi_t_hat,
                             n_source=n_source, n_target=N_TARGET, seed=seed, rep=rep,
                             pi_hat=pi_hat, time_s=elapsed, failed=failed))
    return rows


def main():
    p = argparse.ArgumentParser(description="CIFAR-10 experiment (Section 6.2).")
    p.add_argument("--embeddings", default=os.path.join("data", "cifar", "CIFAR_embeddings_50.csv"))
    p.add_argument("--labels", default=os.path.join("data", "cifar", "CIFAR_labels.csv"))
    p.add_argument("--out", default=os.path.join("results", "cifar"))
    p.add_argument("--tasks", nargs="+", default=TASKS, choices=TASKS)
    p.add_argument("--pi-targets", nargs="+", type=float, default=PI_TARGETS)
    p.add_argument("--n-source", nargs="+", type=int, default=N_SOURCE_VALUES)
    p.add_argument("--n-reps", type=int, default=N_REPS)
    p.add_argument("--methods", nargs="+", default=None,
                   help="method names, or 'manuscript' for the 7 of Figs 3-4 (default: all 20)")
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()

    if a.methods == ["manuscript"]:
        methods = CIFAR_METHODS
    else:
        methods = a.methods or METHOD_NAMES
        unknown = set(methods) - set(METHOD_NAMES)
        if unknown:
            p.error(f"unknown methods: {sorted(unknown)}")

    os.makedirs(a.out, exist_ok=True)
    out_path = os.path.join(a.out, "CIFAR_vary_n.csv")
    jobs = [("CIFAR", task, pi_t, n_s, a.n_reps, methods, a.embeddings, a.labels)
            for task, pi_t, n_s in product(a.tasks, a.pi_targets, a.n_source)]

    t0, rows = time.time(), []

    def consume(r, n):
        rows.extend(r)
        pd.DataFrame(rows).to_csv(out_path, index=False)   # checkpoint
        print(f"  cell {n}/{len(jobs)}: {r[0]['scenario']} pi'={r[0]['pi_target']} "
              f"n_source={r[0]['n_source']}  {time.time() - t0:.0f}s", flush=True)

    if a.workers <= 1:
        for n, job in enumerate(jobs, 1):
            consume(run_cell(job), n)
    else:
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            futures = [pool.submit(run_cell, j) for j in jobs]
            for n, fut in enumerate(as_completed(futures), 1):
                consume(fut.result(), n)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
