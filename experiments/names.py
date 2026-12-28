"""
Method names: the 20 configurations (in the order of the stored result
arrays), the subsets reported in the manuscript and their display names.
Pure data, no dependencies, so the figure notebooks can import it without
the estimator packages.
"""

METHOD_NAMES = [
    "PRE_U_grid", "PRE_U_grid_asvarPT", "PRE_V_laplace_1op",
    "KRE_U_grid", "KRE_U_grid_asvarPT",
    "VAR", "VAR_split", "VAR_split_LOO",
    "VAR_asvarPT", "VAR_asvarPT_split", "VAR_asvarPT_split_LOO",
    "VIS", "VIS_LOO", "VIS_split", "VIS_split_LOO",
    "TWO_grid_lam0", "TWO_grid_lam1em4", "CCE_grid_lam0", "CCE_grid_lam1em4",
    "LDA",
]

#: The 18 estimators of Section 6.1 (the lambda = 1e-4 variants are not reported).
MANUSCRIPT_METHODS = [m for m in METHOD_NAMES if not m.endswith("lam1em4")]

#: The 7 estimators of Section 6.2 (CIFAR), named as in the manuscript text.
#: NB: the text's names come from the swapped display labels; see
#: docs/code_vs_manuscript.md, item 1.
CIFAR_METHODS = ["PRE_U_grid_asvarPT", "KRE_U_grid", "TWO_grid_lam0",
                 "CCE_grid_lam0", "VIS_split", "VAR_asvarPT_split", "LDA"]

#: Names used in the manuscript, following the criterion actually used
#: (EST.VAR = target-sample variance, EST.VAR-MIX = mixture).
DISPLAY_NAMES = {
    "PRE_U_grid":            "PRE-U (GRID-EST.VAR-MIX)",
    "PRE_U_grid_asvarPT":    "PRE-U (GRID-EST.VAR)",
    "PRE_V_laplace_1op":     "PRE-V-Lap (1/p)",
    "KRE_U_grid":            "KRE-U (GRID-EST.VAR-MIX)",
    "KRE_U_grid_asvarPT":    "KRE-U (GRID-EST.VAR)",
    "VAR":                   "VAR (MIX)",
    "VAR_split":             "VAR (MIX, split)",
    "VAR_split_LOO":         "VAR (MIX, split+LOO)",
    "VAR_asvarPT":           "VAR",
    "VAR_asvarPT_split":     "VAR (split)",
    "VAR_asvarPT_split_LOO": "VAR (split+LOO)",
    "VIS":                   "VIS (MIX)",
    "VIS_LOO":               "VIS (MIX, LOO)",
    "VIS_split":             "VIS (MIX, split)",
    "VIS_split_LOO":         "VIS (MIX, split+LOO)",
    "TWO_grid_lam0":         "TWO (MIX)",
    "TWO_grid_lam1em4":      "TWO (MIX, lambda=1e-4)",
    "CCE_grid_lam0":         "CCE (MIX)",
    "CCE_grid_lam1em4":      "CCE (MIX, lambda=1e-4)",
    "LDA":                   "LDA",
}
