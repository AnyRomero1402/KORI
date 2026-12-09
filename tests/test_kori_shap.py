"""SHAP en NumPy: los aportes suman la diferencia entre la predicción y el valor base."""
import sys
import unittest
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import kori_shap as KS  # noqa: E402


class TestKoriShap(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.x = rng.normal(size=(120, 5))
        self.y = (self.x[:, 0] + .5 * self.x[:, 1] > 0).astype(int)

    def test_tree_efficiency(self):
        rf = RandomForestClassifier(n_estimators=20, random_state=0).fit(self.x, self.y)
        v, base = KS.tree_shap(rf, self.x[:5], self.x[50:80])
        p = rf.predict_proba(self.x[:5])[:, 1]
        self.assertTrue(np.allclose(v.sum(1) + base, p, atol=1e-9))

    def test_permutation_efficiency(self):
        lr = LogisticRegression().fit(self.x, self.y)
        f = lambda z: lr.predict_proba(z)[:, 1]
        v, base = KS.permutation_shap(f, self.x[:3], self.x[50:60], n_permutations=3)
        self.assertTrue(np.allclose(v.sum(1) + base, f(self.x[:3]), atol=1e-9))


if __name__ == '__main__':
    unittest.main()
