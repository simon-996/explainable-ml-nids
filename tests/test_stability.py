import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.e1 import digest
from src.flows import FEATURES
from src.protocol import CONFIG
from src.repeats import FINGERPRINTS, save, schedule

from src.stability.summary import agreement, bootstrap, load_runs, rank, summarize_case


class StabilityTests(unittest.TestCase):
    def test_absolute_order_stable_ties_and_signs(self):
        a = [3, -7, 6, 1, 2, 0]
        b = [3, 7, 6, 0, 2, 1]
        self.assertEqual(rank([-1, 1, 0], 2), [0, 1])
        j, rho, signs = agreement(rank(a), rank(b), a, b)
        self.assertAlmostEqual(j, 4/6)
        self.assertAlmostEqual(rho, 1)
        self.assertEqual(signs, .75)

    def test_rerank_only_common_entries_and_undefined(self):
        self.assertEqual(agreement([0, 4, 2], [2, 0])[1], -1)
        self.assertEqual(agreement([], []), (None, None, None))
        self.assertEqual(agreement([0], [0], [0], [1]), (1, None, None))

    def test_fit_flips_are_separate_from_surrogate_disagreement(self):
        rows = [dict(row=7, stratum="FP", score=x, shap_base=0., shap=[x]+[0.]*7,
                     lime=[1.]*8, lime_prediction=.4, lime_r2=.2, shap_ms=2., lime_ms=1.)
                for x in [.6, .4, 0.]]
        s = summarize_case(rows)
        self.assertEqual(s["changed"], 2)
        self.assertEqual(s["lime_disagrees"], 1)
        self.assertEqual(s["shap"]["undefined_sign"], 2)
        self.assertEqual(s["lime"]["jaccard"], 1)

    def test_stratified_paired_draws(self):
        rows = [dict(stratum=k, shap={"jaccard": i+.25}, lime={"jaccard": i})
                for k in ("TN","FP","FN","TP") for i in (0., .5)]
        a = bootstrap(rows, "jaccard")
        self.assertEqual(a, bootstrap(rows, "jaccard"))
        self.assertEqual(a["shap_minus_lime"], [.25, .25, .25])
        self.assertEqual(a["lime"][0], .25)

    def test_reject_incomplete_or_changed_run(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            manifest = dict(config_sha256=digest(CONFIG), features=FEATURES,
                            fingerprints=FINGERPRINTS, runs={})
            save(folder/"manifest.json", manifest)
            with self.assertRaisesRegex(ValueError, "incomplete"):
                load_runs(folder)
            manifest["runs"] = {f"model-{m}-explainer-{e}.json": "changed" for m, e in schedule()}
            save(folder/"manifest.json", manifest)
            save(folder/"model-17-explainer-17.json", {})
            with self.assertRaisesRegex(ValueError, "digest"):
                load_runs(folder)
