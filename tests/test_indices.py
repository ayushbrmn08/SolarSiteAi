"""Checks of the index logic on tiny hand-made arrays (no project data needed).

Run: python tests/test_indices.py
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from solarsiteai.indices import indices as I

inside = np.ones((4, 4), bool)
x = np.arange(16, dtype=float).reshape(4, 4)            # 0 ... 15, increasing
arrays = {"up": x, "down": x, "flat": np.ones((4, 4))}

# 1. scale01 maps to 0-1 and a constant layer carries no information
s = I.scale01(x, inside)
assert s.min() == 0 and s.max() == 1 and np.all(np.diff(s.ravel()) >= 0)
assert np.all(I.scale01(arrays["flat"], inside) == 0)

# 2. positive weight: higher is better, negative weight: lower is better
up = I.build_index({"up": 1.0}, arrays, {}, inside)
down = I.build_index({"down": -1.0}, arrays, {}, inside)
assert np.allclose(up, s) and np.allclose(down, 1 - s)

# 3. weights are renormalised, so only their ratio matters
a = I.build_index({"up": 0.2, "down": -0.6}, arrays, {}, inside)
b = I.build_index({"up": 1.0, "down": -3.0}, arrays, {}, inside)
assert np.allclose(a, b) and 0 <= a.min() and a.max() <= 1

# 4. an index can be built from other indices and parameters
c = I.build_index({"idx": 0.5, "up": 0.5}, arrays, {"idx": down}, inside)
assert np.allclose(c, 0.5 * down + 0.5 * s)

# 5. bad input is rejected with a clear message
for bad in ({"nope": 1.0}, {"up": 0.0}):
    try:
        I.build_index(bad, arrays, {}, inside)
        raise SystemExit("bad spec was accepted")
    except ValueError:
        pass
assert I.parse_custom("up:+0.4,down:-0.3") == {"up": 0.4, "down": -0.3}
for bad in ("up 0.4", "up:abc", ""):
    try:
        I.parse_custom(bad)
        raise SystemExit("bad custom text was accepted")
    except ValueError:
        pass

# 6. priority areas: the best 25% of the eligible cells
cfg = type("C", (), {"cell_size_m": 1000.0})()
layers = {"dist_grid": x, "dist_road": x}
eligible = np.ones((4, 4), bool)
mask, table = I.priority_areas(x, eligible, 0.25, cfg, layers)
assert mask.sum() == 4 and mask.ravel()[-4:].all() and table["area_ha"].sum() == 400
print("all index checks passed")
