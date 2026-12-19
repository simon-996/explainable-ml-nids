import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src import unsw
from src.e1 import digest


def sample():
    values = np.arange(100).repeat(2)
    frame = pd.DataFrame({col: values for col in unsw.FEATURES})
    frame["id"] = np.arange(1, 201)
    frame["label"] = values % 2
    frame["attack_cat"] = np.where(frame.label, "Generic", "Normal")
    frame["sttl"] = frame.label
    return frame


class ReplicationTests(unittest.TestCase):
    def test_group_disjoint_repeatable_and_no_target_fields(self):
        frame = sample()
        x, groups, fit, val = unsw.split(frame)
        self.assertEqual(list(x), ["dur", "spkts", "dpkts", "sbytes", "dbytes",
                                   "rate", "smean", "dmean"])
        self.assertFalse(set(groups[fit]) & set(groups[val]))
        self.assertEqual(sorted([*fit, *val]), list(range(len(frame))))
        self.assertTrue(np.array_equal(val, unsw.split(frame)[3]))
        frame.loc[0, ["label", "attack_cat"]] = [1, "Generic"]
        self.assertTrue(np.array_equal(val, unsw.split(frame)[3]))

    def test_invalid_training_rows_rejected(self):
        for column, value in [("label", 2), ("attack_cat", "Generic"),
                              ("id", 2), ("sbytes", np.inf), ("dur", np.nan)]:
            frame = sample()
            frame[column] = frame[column].astype(float if column != "attack_cat" else str)
            frame.loc[0, column] = value
            with self.subTest(column=column), self.assertRaises(ValueError):
                unsw.split(frame)

    def test_reserved_file_only_hashed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train, test = [root / filename for filename in unsw.FILES]
            sample().to_csv(train, index=False)
            test.write_bytes(b"opaque reserved data")
            checks = {p.name: digest(p) for p in (train, test)}
            with patch.object(unsw, "FILES", checks), patch.object(unsw, "TRAIN_ROWS", 200):
                out = root / "run"
                report = unsw.run(root, out)
                self.assertEqual(report["split_sha256"], digest(out / "membership.csv"))
                self.assertEqual(report["counts"], {"fit": 160, "validation": 40})
                for m in report["validation"].values():
                    self.assertEqual(sum(m["confusion_tn_fp_fn_tp"]), 40)
                with self.assertRaises(FileExistsError):
                    unsw.run(root, out)
                test.write_bytes(train.read_bytes())
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    unsw.run(root, root / "other")
