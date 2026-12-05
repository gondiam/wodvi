"""El check del repo: Python y web/analysis.js calculan las mismas features y el mismo MLP, y la lógica web cuenta bien.

    uv run python test_parity.py
"""
import json
import subprocess
import tempfile
import warnings

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from wod import EQUIPMENT, WIN, mlp_json, parse_choice, pose_features

warnings.filterwarnings("ignore")
rng = np.random.default_rng(0)

assert parse_choice("It's a power clean.", ["clean", "power clean"]) == "power clean"
assert parse_choice("Yes", ["yes", "no"]) == "yes"
assert parse_choice("I don't know", ["yes", "no"]) is None
assert parse_choice("running", ["run"]) is None

kp = rng.uniform(100, 600, (WIN, 33, 2))
kp[[3, 7]] = np.nan  # frames sin pose
equip = rng.integers(0, 2, len(EQUIPMENT))
f = pose_features(kp, equip)
assert np.allclose(f, pose_features(kp * 2.5 + [40, -15], equip), atol=1e-4), "deben ignorar escala y posición"

X = rng.normal(size=(300, len(f)))
y = np.array(["snatch", "clean", "row"])[rng.integers(0, 3, 300)]
sc = StandardScaler().fit(X)
clf = MLPClassifier((16,), max_iter=300, random_state=0).fit(sc.transform(X), y)
fx = {
    "kp": [[[None, None]] * 33 if np.isnan(fr[0, 0]) else fr.tolist() for fr in kp],
    "equip": equip.tolist(), "features": f.tolist(), "mlp": mlp_json(sc, clf),
    "xs": X[:30].tolist(), "preds": clf.predict(sc.transform(X[:30])).tolist(),
}
with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as t:
    json.dump(fx, t)
subprocess.run(["node", "web/test.mjs", t.name], check=True)
print("ok")
