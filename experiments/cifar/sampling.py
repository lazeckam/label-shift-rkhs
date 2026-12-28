"""
Loading the CIFAR-10 features and drawing one label-shift sample.

Ported from ``rkhs_claude/simulations_stage_2/sample_cifar.py``; sampling
is identical for a given seed.
"""

import numpy as np
import pandas as pd

#: The three tasks of Section 6.2 (CIFAR-10 class indices).
CIFAR_TASKS = {
    "easy":      dict(labels_plus=[6], labels_minus=[8]),                  # frog vs ship
    "difficult": dict(labels_plus=[3], labels_minus=[5]),                  # cat vs dog
    "groups":    dict(labels_plus=[2, 3, 4, 5, 6, 7], labels_minus=[0, 1, 8, 9]),  # animals vs vehicles
}


def load_features(embeddings_path, labels_path):
    """Return (X, y) from the CSV files written by make_embeddings.py."""
    def read(path):
        df = pd.read_csv(path)
        if df.columns[0] == "Unnamed: 0" or str(df.columns[0]).strip() == "":
            df = df.iloc[:, 1:]          # drop the index column written by to_csv
        return df
    X = read(embeddings_path).to_numpy(dtype=float)
    y = read(labels_path).iloc[:, -1].to_numpy().astype(int)
    if X.shape[0] != y.shape[0]:
        raise ValueError(f"row count mismatch: X {X.shape[0]} vs y {y.shape[0]}")
    return X, y


def draw_sample(X, y, labels_plus, labels_minus, n_plus, n_minus, n_target,
                pi_target, seed):
    """
    Draw disjoint source samples (n_plus positives, n_minus negatives) and a
    target sample of size n_target with Binomial(n_target, pi_target)
    positives, all without replacement.

    Returns (X_plus, X_minus, X_target, realised fraction of positives in the target).
    """
    rng = np.random.default_rng(int(seed))
    idx_plus = np.flatnonzero(np.isin(y, list(labels_plus)))
    idx_minus = np.flatnonzero(np.isin(y, list(labels_minus)))

    n_t_plus_max = int(round(pi_target * n_target)) + 20
    n_t_minus_max = n_target - int(round(pi_target * n_target)) + 20
    if n_plus + n_t_plus_max > len(idx_plus) or n_minus + n_t_minus_max > len(idx_minus):
        raise ValueError("not enough observations in one of the classes")

    perm_plus = rng.permutation(idx_plus)
    perm_minus = rng.permutation(idx_minus)

    n_target_plus = int(rng.binomial(n_target, pi_target))
    n_target_minus = n_target - n_target_plus

    X_plus = X[perm_plus[:n_plus]]
    X_minus = X[perm_minus[:n_minus]]
    X_target = np.vstack([X[perm_plus[n_plus:n_plus + n_target_plus]],
                          X[perm_minus[n_minus:n_minus + n_target_minus]]])
    X_target = X_target[rng.permutation(X_target.shape[0])]
    return X_plus, X_minus, X_target, n_target_plus / max(1, n_target)


def standardise_jointly(*arrays):
    """Centre and scale all columns using the pooled mean / sd of the given samples."""
    X_all = np.vstack(arrays)
    mu = X_all.mean(axis=0)
    sd = X_all.std(axis=0, ddof=0)
    sd = np.where(sd == 0, 1.0, sd)
    return tuple((x - mu) / sd for x in arrays)
