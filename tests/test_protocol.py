import unittest

from src.flows import demo, prepare, partitions, FEATURES
from src.protocol import checked_split, duration_sensitivity, protocol


class ProtocolTests(unittest.TestCase):
    def test_frozen_settings_match_implementations(self):
        config = protocol()
        self.assertEqual(config["threshold"], 0.5)
        self.assertEqual(config["cic"]["gap_seconds"], 60)
        self.assertEqual(config["models"]["LightGBM"]["random_state"], 17)
        self.assertFalse(config["score_test"])

    def test_imputation_keeps_zero_and_training_median(self):
        rows = prepare(demo(), "%Y-%m-%d %H:%M:%S")
        train, val, test = partitions(rows)
        col = FEATURES[0]
        rows.loc[train, col] = 7.
        rows.loc[val | test, col] = 200.
        rows.loc[[0, 70, 85], col] = -1.
        rows.loc[1, col] = 0.
        x, z, counts = duration_sensitivity(rows, train, val)
        self.assertEqual(counts, {"train": 1, "validation": 1})
        self.assertEqual((x.loc[0, col], x.loc[1, col], z.loc[70, col]), (7, 0, 7))
        self.assertEqual(rows.loc[0, col], -1)
        self.assertFalse(set(z.index) & set(rows.index[test]))
        with self.assertRaises(ValueError):
            duration_sensitivity(rows, train, val | train)

    def test_reject_unrecognized_membership(self):
        rows = prepare(demo(), "%Y-%m-%d %H:%M:%S")
        with self.assertRaisesRegex(ValueError, "membership"):
            checked_split(rows, "bad")
