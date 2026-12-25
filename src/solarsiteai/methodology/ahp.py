"""AHP (Analytic Hierarchy Process): turn pairwise judgments into criterion weights and check consistency.

You compare every pair of criteria on Saaty's scale (row vs column):
    1 equal   3 moderately more important   5 strongly   7 very strongly   9 extremely   (2, 4, 6, 8 in between)
Fill only the upper triangle of the CSV; the lower triangle is filled with the reciprocals automatically.
"""
import numpy as np
import pandas as pd

# Plain-language names used in the expert form, in matrix order (code name -> label shown to experts)
CRITERIA_LABELS = {
    "ghi": "Solar radiation (sunlight received)",
    "slope": "Terrain slope (flatter is better)",
    "dist_grid": "Distance to power grid (closer is better)",
    "dist_road": "Distance to roads (closer is better)",
    "income": "Economic activity of the area",
    "ndvi": "Vegetation cover (less is better)",
    "temp": "Air temperature (cooler is better)",
}

# Random consistency index for matrices of size 1..10 (Saaty)
RANDOM_INDEX = {1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49}


def load_matrix(path):
    """Read the pairwise comparison CSV (first column = criterion names, '#' lines are comments)."""
    df = pd.read_csv(path, index_col=0, comment="#")
    if list(df.index) != list(df.columns):
        raise ValueError("AHP matrix rows and columns must list the same criteria in the same order.")
    A = df.to_numpy(float)
    n = len(A)
    for i in range(n):
        A[i, i] = 1.0
        for j in range(i + 1, n):
            if not 1 / 9 - 1e-9 <= A[i, j] <= 9 + 1e-9:
                raise ValueError(f"Judgment {df.index[i]} vs {df.columns[j]} = {A[i, j]} is outside Saaty's 1/9 to 9 scale.")
            A[j, i] = 1.0 / A[i, j]
    return list(df.index), A


def weights_from_matrix(A):
    """Principal-eigenvector weights, lambda_max and consistency ratio (CR below 0.10 is acceptable)."""
    n = len(A)
    vals, vecs = np.linalg.eig(A)
    k = np.argmax(vals.real)
    w = np.abs(vecs[:, k].real)
    w = w / w.sum()
    lam = float(vals[k].real)
    ci = (lam - n) / (n - 1) if n > 2 else 0.0
    cr = ci / RANDOM_INDEX[n] if RANDOM_INDEX.get(n, 0) else 0.0
    return w, lam, cr


def load_weights(path):
    """Criterion weights (dict) from the matrix file, plus its consistency ratio."""
    names, A = load_matrix(path)
    w, lam, cr = weights_from_matrix(A)
    print(f"AHP: lambda_max = {lam:.3f}, consistency ratio = {cr:.3f}" + ("" if cr < 0.10 else "  <-- above 0.10, revisit your judgments"))
    return dict(zip(names, w)), cr
