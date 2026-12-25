"""Combine the filled-in expert forms into ahp_matrix.csv.

    1. Put every returned form (.xlsx) in the folder  expert_forms/
    2. python data_prep/combine_expert_judgments.py

Judgments of several experts are combined with the geometric mean (the standard way to aggregate AHP judgments).
The script reports each expert's own consistency ratio and the combined one. Forms with missing answers are skipped.
Needs: pip install openpyxl
"""
import glob
import itertools
import math
import os
import sys

import numpy as np
import pandas as pd
from openpyxl import load_workbook

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "src"))
from solarsiteai.methodology import ahp
from solarsiteai.methodology.ahp import CRITERIA_LABELS

FORMS_DIR = os.path.join(HERE, "expert_forms")
AHP_MATRIX_OUT = os.path.join(ROOT, "src", "solarsiteai", "methodology", "ahp_matrix.csv")
FIRST_ROW = 8


def respondent(path):
    """Name and role written on the form, so the matrix file records where the judgments came from."""
    ws = load_workbook(path, data_only=True)["Judgments"]
    return f"{ws['C3'].value} ({ws['C4'].value})"


def read_form(path):
    """Return {(i, j): ratio} for the 21 pairs, or raise ValueError if anything is missing."""
    ws = load_workbook(path, data_only=True)["Judgments"]
    code_of = {label: code for code, label in CRITERIA_LABELS.items()}
    order = {code: i for i, code in enumerate(CRITERIA_LABELS)}
    out = {}
    for r in range(FIRST_ROW, FIRST_ROW + 21):
        a, b = ws[f"B{r}"].value, ws[f"C{r}"].value
        choice, strength = ws[f"D{r}"].value, ws[f"E{r}"].value
        if a not in code_of or b not in code_of:
            raise ValueError(f"row {r}: factor names were changed")
        if choice not in ("A", "B", "Equal"):
            raise ValueError(f"row {r}: 'More important' is empty")
        if choice == "Equal":
            ratio = 1.0
        else:
            if strength is None:
                raise ValueError(f"row {r}: 'How much more' is empty")
            s = float(strength)
            ratio = s if choice == "A" else 1.0 / s
        out[(order[code_of[a]], order[code_of[b]])] = ratio
    return out


def to_matrix(pair_ratios, n):
    A = np.ones((n, n))
    for (i, j), v in pair_ratios.items():
        A[i, j], A[j, i] = v, 1.0 / v
    return A


def main():
    names = list(CRITERIA_LABELS)
    n = len(names)
    files = sorted(glob.glob(os.path.join(FORMS_DIR, "*.xlsx")))
    if not files:
        sys.exit(f"No forms found. Put the returned .xlsx files in {FORMS_DIR}")

    good, rows, sources = [], [], []
    for f in files:
        try:
            pairs = read_form(f)
        except ValueError as err:
            print(f"SKIPPED {os.path.basename(f)}: {err}")
            continue
        w, _, cr = ahp.weights_from_matrix(to_matrix(pairs, n))
        flag = "" if cr < 0.10 else "  <-- inconsistent, ask the expert to review"
        print(f"{os.path.basename(f)}: consistency ratio {cr:.3f}{flag}")
        good.append(pairs)
        sources.append(respondent(f))
        rows.append({"expert": os.path.basename(f), "consistency_ratio": cr, **dict(zip(names, w))})
    if not good:
        sys.exit("No complete forms to combine.")

    combined = {k: math.exp(np.mean([math.log(g[k]) for g in good])) for k in good[0]}
    A = to_matrix(combined, n)
    w, lam, cr = ahp.weights_from_matrix(A)
    print(f"\nCombined from {len(good)} expert(s): lambda_max = {lam:.3f}, consistency ratio = {cr:.3f}"
          + ("" if cr < 0.10 else "  <-- above 0.10"))
    if len(good) < 3:
        print("Note: 3 or more experts are recommended.")
    print(pd.Series(dict(zip(names, w))).round(3).sort_values(ascending=False).to_string())

    with open(AHP_MATRIX_OUT, "w") as fh:
        fh.write(f"# Pairwise judgments combined (geometric mean) from {len(good)} form(s). Consistency ratio {cr:.3f}.\n")
        for src in sources:
            fh.write(f"# Source: {src}\n")
        fh.write("# Saaty 1-9 scale, row vs column. Upper triangle is used; the lower triangle is the reciprocal.\n")
        fh.write("criterion," + ",".join(names) + "\n")
        for i, nm in enumerate(names):
            fh.write(nm + "," + ",".join("" if j < i else ("1" if j == i else f"{A[i, j]:.4f}") for j in range(n)) + "\n")
    os.makedirs(os.path.join(ROOT, "outputs", "tables"), exist_ok=True)
    rows.append({"expert": "COMBINED", "consistency_ratio": cr, **dict(zip(names, w))})
    pd.DataFrame(rows).to_csv(os.path.join(ROOT, "outputs", "tables", "ahp_expert_summary.csv"), index=False)
    print("\nWrote ahp_matrix.csv and outputs/ahp_expert_summary.csv")


if __name__ == "__main__":
    main()
