import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src import flows, heldout as h, unsw
from src.e1 import digest, detectors


class ReportingTests(unittest.TestCase):
    def test_threshold_and_denominators(self):
        report = h.metrics(["N", "N", "A", "A", "B"], [.49, .5, .5, .9, 0], "N", ["A", "B", "C"])
        self.assertEqual(report["confusion_tn_fp_fn_tp"], [1, 1, 1, 2])
        self.assertEqual((report["f1"], report["recall"], report["fpr"]), (2/3, 2/3, .5))
        self.assertEqual(report["families"]["B"]["misses"], 1)
        self.assertEqual(report["families"]["A"]["recall"], 1)
        self.assertIsNone(report["families"]["C"]["recall"])
        self.assertTrue(report["families"]["C"]["small"])
        self.assertEqual((report["normal"], report["attack"]), (2, 3))

    def test_undefined_and_small_groups(self):
        result = h.metrics(["N"], [0], "N", [])
        for k in ("f1", "recall"):
            self.assertIsNone(result[k])
        result = h.metrics(["A"]*29 + ["B"]*30, [0]*59, "N", ["A", "B"])
        self.assertIsNone(result["fpr"])
        self.assertTrue(result["families"]["A"]["small"])
        self.assertFalse(result["families"]["B"]["small"])

    def test_invalid_predictions_or_unknown_family(self):
        for scores in ([np.nan], [-.1], [1.1], [], [.2, .3], [[.3]]):
            with self.assertRaises(ValueError):
                h.metrics(["N"], scores, "N", [])
        with self.assertRaises(ValueError):
            h.metrics(["Z"], [.5], "N", ["A"])

    def test_label_alignment_and_prediction_drift(self):
        z = pd.DataFrame({"x": [0, 1]})
        labels = pd.Series(["N", "A"])
        with self.assertRaisesRegex(ValueError, "Misaligned"):
            h.evaluate({}, z, labels.iloc[::-1], "N", ["A"])

        class ChangingModel:
            calls = 0

            def predict_proba(self, rows):
                self.calls += 1
                return np.tile([1-self.calls/10, self.calls/10], (len(rows), 1))

        with self.assertRaisesRegex(ValueError, "probabilities changed"):
            h.evaluate({"RandomForest": ChangingModel()}, z, labels, "N", ["A"])

    def test_frozen_configuration(self):
        cfg, review = h.settings()
        self.assertFalse(cfg["score_test"])
        self.assertEqual(review["condition_c"], "groups-0")
        with patch.object(h, "REVIEW_HASH", "changed"), self.assertRaises(ValueError):
            h.settings()


class SyntheticRelease(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.output = root / "local"
        self.test = root / h.TEST
        values = np.arange(100).repeat(2)
        frame = pd.DataFrame({c: values for c in unsw.FEATURES})
        frame["id"] = np.arange(1, 201)
        frame["label"] = values % 2
        frame["attack_cat"] = np.where(frame.label, "A", "Normal")
        frame.to_csv(root / unsw.TRAIN, index=False)
        frame.iloc[:20].to_csv(self.test, index=False)
        _, groups, fit, val = unsw.split(frame)
        membership = pd.DataFrame({"id": frame.id, "group": groups, "partition": "fit"})
        membership.loc[val, "partition"] = "validation"
        cfg, review = h.settings()
        cfg["unsw"]["sha256"] = {k: digest(root/k) for k in unsw.FILES}
        cfg["unsw"]["split_sha256"] = hashlib.sha256(
            membership.to_csv(index=False, lineterminator="\n").encode()).hexdigest()
        rows = flows.prepare(flows.demo(), "%Y-%m-%d %H:%M:%S")
        train, valid, test = flows.partitions(rows)
        train_x, _ = flows.matrices(rows, train, valid)
        model = detectors()[1]["LightGBM"].fit(train_x, rows.Label[train].ne("BENIGN").astype(int))
        trees = json.dumps(model.booster_.dump_model()["tree_info"], sort_keys=True).encode()
        review["trees_sha256"] = hashlib.sha256(trees).hexdigest()
        self.cfg = cfg
        self.review = review
        self.rev = dict(commit="a"*40, dirty=False)
        for mock in (
            patch.object(h, "OUT", self.output), patch.object(h, "UNSW", root),
            patch.object(h, "COUNTS", {"cic": [210, 45, 45], "unsw": [160, 40, 20]}),
            patch.object(h, "settings", return_value=(cfg, review)),
            patch.object(h, "development", return_value=(rows, train, valid)),
            patch.object(h, "revision", return_value=self.rev),
        ):
            mock.start()
            self.addCleanup(mock.stop)

    def test_preparation_hashes_only_then_single_complete_run(self):
        with patch.object(pd, "read_csv", wraps=pd.read_csv) as read, patch.object(h, "evaluate") as score:
            key = h.run()
            score.assert_not_called()
            self.assertEqual([c.args[0].name for c in read.call_args_list], [unsw.TRAIN])
        self.assertEqual(key, digest(self.output/"freeze.json"))
        with self.assertRaises(FileExistsError):
            h.run()
        with self.assertRaises(ValueError):
            h.run("0"*64)
        h.run(key)
        attempt = self.output/"attempt"
        receipt = json.loads((attempt/"complete.json").read_text())
        self.assertEqual(receipt["report_sha256"], digest(attempt/"report.json"))
        report = json.loads((attempt/"report.json").read_text())
        self.assertEqual(report["freeze_sha256"], key)
        for dataset, count in (("cic", 45), ("unsw", 20)):
            models = report[dataset]["models"]
            self.assertEqual(set(models), {"RandomForest", "LightGBM"})
            for scores in models.values():
                self.assertEqual(sum(scores["confusion_tn_fp_fn_tp"]), count)
                self.assertEqual(len(scores["batch_seconds"]), 5)
                self.assertEqual(sum(f["misses"] for f in scores["families"].values()),
                                 scores["confusion_tn_fp_fn_tp"][2])
        with self.assertRaises(FileExistsError):
            h.run(key)

    def test_dirty_or_changed_revision(self):
        self.rev["dirty"] = True
        with self.assertRaises(ValueError):
            h.run()
        self.rev["dirty"] = False
        key = h.run()
        self.rev["commit"] = "b"*40
        with self.assertRaises(ValueError):
            h.run(key)
        self.assertFalse((self.output/"attempt").exists())

    def test_tampered_freeze_with_recomputed_key(self):
        h.run()
        path = self.output/"freeze.json"
        data = json.loads(path.read_text())
        data["plan"]["e1"]["threshold"] = .7
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "plan changed"):
            h.run(digest(path))
        self.assertFalse((self.output/"attempt").exists())

    def test_no_fit_during_preparation_and_exact_fit_sizes_at_release(self):
        with patch.object(h, "fit_models", wraps=h.fit_models) as fit:
            key = h.run()
            fit.assert_not_called()
            h.run(key)
            self.assertEqual([len(call.args[0]) for call in fit.call_args_list], [210, 160])

    def test_changed_membership_or_file(self):
        sha = self.cfg["unsw"]["split_sha256"]
        self.cfg["unsw"]["split_sha256"] = "wrong"
        with self.assertRaisesRegex(ValueError, "membership"):
            h.run()
        self.cfg["unsw"]["split_sha256"] = sha
        key = h.run()
        self.test.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            h.run(key)
        self.assertFalse((self.output/"attempt").exists())

    def test_interruption_retains_lock(self):
        key = h.run()
        with patch.object(h, "evaluate", side_effect=RuntimeError), self.assertRaises(RuntimeError):
            h.run(key)
        self.assertFalse((self.output/"attempt/complete.json").exists())
        with self.assertRaises(FileExistsError):
            h.run(key)

    def test_wrong_tree_stops_before_predictions(self):
        self.review["trees_sha256"] = "wrong"
        key = h.run()
        with patch.object(h, "evaluate") as evaluate, self.assertRaisesRegex(ValueError, "tree"):
            h.run(key)
        evaluate.assert_not_called()
