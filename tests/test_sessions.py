import unittest

import numpy as np
import pandas as pd

from src.sessions import session_ids, isolate


def flows():
    return pd.DataFrame({
        "Source IP": ["a", "b", "a", "a", "a", "a"],
        "Source Port": [10, 80, 10, 10, 10, 10],
        "Destination IP": ["b", "a", "b", "b", "b", "b"],
        "Destination Port": [80, 10, 80, 80, 80, 81],
        "Protocol": [6, 6, 6, 6, 17, 6],
        "Timestamp": pd.Timestamp("2017-07-05") + pd.to_timedelta([0, 300, 600, 901, 5, 5], unit="s"),
    }, index=[10, 20, 30, 40, 50, 60])


class SessionTests(unittest.TestCase):
    def test_bidirectional_gap_and_transitivity(self):
        x = flows().sample(frac=1, random_state=1)
        g = session_ids(x, 300)
        self.assertTrue(g.index.equals(x.index))
        self.assertEqual(g[10], g[20])
        self.assertEqual(g[10], g[30])
        self.assertEqual(g.nunique(), 4)
        self.assertEqual(session_ids(x, 299).nunique(), 6)

    def test_later_partition_wins_without_reassignment(self):
        ids = pd.Series([1, 2, 3, 1, 2, 4, 2, 5])
        part = np.array([0, 0, 0, 1, 1, 1, 2, 2])
        masks = tuple(pd.Series(part == i) for i in range(3))
        kept = isolate(ids, masks)
        self.assertEqual([list(ids[m]) for m in kept], [[3], [1, 4], [2, 5]])
        self.assertTrue(kept[2].equals(masks[2]))
        self.assertTrue(all((~new | old).all() for old, new in zip(masks, kept)))

    def test_missing_key_or_invalid_gap_rejected(self):
        for col in flows().columns:
            with self.assertRaises(ValueError):
                session_ids(flows().assign(**{col: None}), 300)
        with self.assertRaises(ValueError):
            session_ids(flows(), 0)


class ComparisonTests(unittest.TestCase):
    def test_same_validation_and_budget(self):
        from src.compare_sessions import fit, metrics
        from src.flows import demo, partitions, prepare
        rows = prepare(demo(), "%Y-%m-%d %H:%M:%S")
        train, val, test = partitions(rows)
        shared = val & (rows.index % 2 == 0)
        for model in fit(rows, train, val, shared).values():
            self.assertEqual(sum(model["full"]["confusion"]), val.sum())
            self.assertEqual(sum(model["common"]["confusion"]), shared.sum())
        self.assertIsNone(metrics([0, 1], [.8, .5])["exploratory_budgets"]["0.01"])
        with self.assertRaises(ValueError):
            fit(rows, train, val, test)

    def test_gap_audit_is_label_blind_and_counts_exclusions(self):
        from src.compare_sessions import gap_audit
        data = flows()
        part = np.array([0, 1, 2, 0, 1, 2])
        masks = tuple(pd.Series(part == i, index=data.index) for i in range(3))
        audit = gap_audit(data, masks, [60, 300])
        self.assertEqual(audit["60"]["excluded_train"], 0)
        self.assertEqual(audit["300"]["excluded_train"], 1)
        self.assertEqual(audit["300"]["excluded_validation"], 1)
        self.assertEqual(audit["300"]["validation_with_train_group"], 1)
