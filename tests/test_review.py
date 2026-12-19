import json
import unittest
from pathlib import Path

import numpy as np

from src.review import pack_case, synthetic, freeze, bundle


class ReviewTests(unittest.TestCase):
    def test_signed_display_uses_anchor_and_rank_uses_refits(self):
        matrix = np.zeros((10, 8))
        matrix[0] = [.1, .12, -.02, .01, .02, .04, -.03, .06]
        matrix[1:, 7] = -.8
        c = pack_case([1]*8, .5, .2, matrix)
        self.assertEqual(set(c), {"fields", "score", "base", "weights", "top", "groups"})
        self.assertEqual(c["top"][0], 1)
        self.assertEqual(c["groups"][0], [7])
        self.assertAlmostEqual(c["weights"][7], .06)
        with self.assertRaises(ValueError):
            pack_case([1]*8, .8, .2, matrix)

    def test_reject_detector_or_arm_drift(self):
        self.assertEqual(freeze()["threshold"], .5)
        bad = freeze() | {"condition_c": "groups-1"}
        with self.assertRaises(ValueError):
            freeze(bad)

    def test_public_fixture_is_reproducible_and_standalone(self):
        payload = synthetic()
        self.assertTrue(payload["synthetic"])
        self.assertEqual(set(payload), {"synthetic", "cases"})
        self.assertEqual(set(payload["cases"][0]), {"fields", "score", "base", "weights", "top", "groups"})
        self.assertEqual(len(payload["cases"]), 6)
        self.assertEqual({c["score"] >= .5 for c in payload["cases"]}, {False, True})
        for c in payload["cases"]:
            self.assertAlmostEqual(c["base"] + sum(c["weights"]), c["score"])
            self.assertEqual(sorted(sum(c["groups"], [])), list(range(8)))
        stored = Path('dashboard/demo.js').read_text().split('=', 1)[1].strip().rstrip(';')
        for a,b in zip(json.loads(stored)["cases"],payload["cases"],strict=True):
            for key in ("score","base","weights","fields"):
                np.testing.assert_allclose(a[key], b[key], rtol=0, atol=1e-8)
            self.assertEqual((a["top"],a["groups"]),(b["top"],b["groups"]))
        html = bundle(payload)
        self.assertNotIn('src="',html)
        self.assertNotIn('href="',html)
        self.assertIn('connect-src',html)
