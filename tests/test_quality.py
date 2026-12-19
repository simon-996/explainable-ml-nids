import unittest

import numpy as np
import pandas as pd

from src.sessions import session_ids
from src.quality import conflict_counts, duration_checks


class QualityTests(unittest.TestCase):
    def setUp(self):
        self.rows = pd.DataFrame({
            "Source IP": ["a", "b", "a", "c", "c"],
            "Source Port": [3, 4, 3, 5, 5],
            "Destination IP": ["b", "a", "b", "d", "d"],
            "Destination Port": [4, 3, 4, 6, 6],
            "Protocol": [6] * 5,
            "Timestamp": pd.Timestamp("2017-07-04") + pd.to_timedelta(
                [0, 10, 180, 20, 81], unit="s"),
            "Flow Duration": [120000000, 1, 2, -2, 1],
        }, index=[4, 7, 3, 1, 9]).sample(frac=1, random_state=17)

    def test_latest_prior_end_inside_key(self):
        original = session_ids(self.rows, 60)
        ids = session_ids(self.rows, 60, use_duration=True)
        self.assertNotEqual(original[4], original[3])
        self.assertEqual(ids[4], ids[3])
        self.assertNotEqual(ids[1], ids[9])
        self.assertNotEqual(ids[4], ids[1])
        self.assertEqual(ids.nunique(), 3)
        self.assertTrue(ids.index.equals(self.rows.index))

    def test_negative_has_zero_span_and_input_is_unchanged(self):
        self.rows.loc[9, "Timestamp"] -= pd.Timedelta(seconds=1)
        ids = session_ids(self.rows, 60, use_duration=True)
        self.assertEqual(ids[1], ids[9])
        self.assertEqual(self.rows.loc[1, "Flow Duration"], -2)

    def test_inconsistent_labels_are_flags(self):
        keys = pd.Series([8, 8, 1, 1, 1, 4])
        labels = pd.Series(["BENIGN", "A", "B", "C", "B", "A"])
        self.assertEqual(conflict_counts(keys, labels),
                         dict(mixed_keys=2, mixed_rows=5, binary_mixed_keys=1,
                              binary_mixed_rows=2))

    def test_duration_rate_check(self):
        sample = pd.DataFrame({"Flow Duration": [-1, 0, 1000000, 500000, 2000000],
                               "Total Fwd Packets": [1]*5, "Total Backward Packets": [1]*5,
                               "Flow Packets/s": [1, np.inf, 2, 4, 20]})
        self.assertEqual(duration_checks(sample), dict(negative=1, zero=1, comparable=3,
                                                      rate_consistent=2))
