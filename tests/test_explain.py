import unittest
from importlib.util import find_spec

import numpy as np
import pandas as pd

from src.e1 import detectors
from src.explain import explain, panel, weights
from src.flows import FEATURES


class ExplanationTests(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame(np.random.default_rng(4).normal(size=(400, 8)), columns=FEATURES)
        self.y = self.data.iloc[:, 0].gt(0).astype(int)

    def test_pool_is_disjoint_and_selection_repeatable(self):
        z = self.data.copy()
        z.iloc[200:] = z.iloc[:200].to_numpy()
        scores = np.arange(len(z)) % 2
        ids, reserve, counts = panel(z, self.y, scores)
        self.assertEqual(len(ids), 32)
        self.assertEqual(set(ids), set(panel(z, self.y, scores)[0]))
        self.assertFalse(set(ids) & set(reserve))
        self.assertFalse(set(map(tuple, z.loc[ids].values)) & set(map(tuple, z.loc[reserve].values)))
        self.assertEqual(sum(counts.values()) + len(reserve), len(z))
        self.assertEqual(len(z.loc[ids].drop_duplicates()), len(ids))

    def test_no_hidden_resampling_or_misaligned_target(self):
        with self.assertRaises(ValueError):
            panel(self.data, self.y, self.y.to_numpy())
        with self.assertRaises(ValueError):
            panel(self.data, self.y.iloc[::-1], self.y.to_numpy())

    def test_feature_mapping_by_index(self):
        self.assertEqual(weights([(1, .4), (0, -.2)], 2), [-.2, .4])
        for pairs in [[(0, .2)], [(0, .2), (0, .1)], [(0, .1), (1, np.nan)]]:
            with self.assertRaises(ValueError):
                weights(pairs, 2)

    @unittest.skipUnless(find_spec("shap") and find_spec("lime"), "install explanation extras")
    def test_probability_scale_and_seeded_replay(self):
        model = detectors()[1]["LightGBM"]
        model.fit(self.data, self.y)
        bg, cases = self.data.iloc[:100], self.data.iloc[100:102]
        first, init = explain(model, bg, cases)
        self.assertEqual(init["method"], "ExactExplainer")
        self.assertEqual(init["coalitions"], 256)
        repeat = explain(model, bg, cases)[0]
        for a, b, prob in zip(first, repeat, model.predict_proba(cases)[:, 1]):
            self.assertAlmostEqual(a["score"], prob)
            self.assertAlmostEqual(a["shap_base"] + sum(a["shap"]), prob, places=5)
            self.assertAlmostEqual(a["lime_intercept"] + sum(a["lime"]), a["lime_prediction"])
            for name, interval in zip(FEATURES, a["lime_intervals"], strict=True):
                self.assertIn(name, interval)
            np.testing.assert_allclose(a["lime"], b["lime"], atol=1e-10)
