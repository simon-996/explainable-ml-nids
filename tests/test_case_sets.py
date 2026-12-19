import unittest
from collections import Counter

import pandas as pd

from src.case_sets import match, allocate, rotations, eligible
from src.flows import FEATURES


def fixture():
    rows = []
    for label, truth, scores in [
        ("BENIGN", 0, [.14, .2, .3, .45, .6, .75, .92]),
        ("one", 1, [.24, .62]), ("two", 1, [.77]),
        ("three", 1, [.9]), ("four", 1, [.98])]:
        for score in scores:
            for delta in [0, .001, .002]:
                rows.append((label, truth, score+delta))
    return pd.DataFrame(rows, columns=["family", "truth", "score"])


class CaseSetTests(unittest.TestCase):
    def test_complete_matched_triplets_and_balance(self):
        data = fixture()
        sets = allocate(match(data), data.score)
        self.assertEqual(sets, allocate(match(data), data.score))
        self.assertEqual(len(set(sum(sets, []))), 36)
        for triplet in zip(*sets):
            subset = data.loc[list(triplet)]
            self.assertEqual(subset.family.nunique(), 1)
            self.assertLessEqual(subset.score.max()-subset.score.min(), .05)
        for group in sets:
            cases = data.loc[group]
            self.assertEqual(Counter(zip(cases.truth, cases.score.ge(.5))),
                             {(0, False): 4, (0, True): 3, (1, False): 1, (1, True): 4})

    def test_bad_input_fails_instead_of_relaxing_match(self):
        for data in (fixture().iloc[:-1], fixture().assign(score=.91)):
            with self.assertRaises(ValueError):
                match(data)

    def test_no_feature_overlap_or_bad_measurements(self):
        z = pd.DataFrame([[i]*8 for i in [1, 1, 2, 3, 4, -1, 5]], columns=FEATURES)
        train = pd.DataFrame([[2]*8], columns=FEATURES)
        self.assertEqual(eligible(z, train, [0, 1, 2, 3, 5, 6], [4]).index.tolist(), [3, 6])
        with self.assertRaises(ValueError):
            eligible(z, train, [3], [3])

    def test_latin_square_and_randomized_blocks(self):
        groups = [[f"S{s}-{j}" for j in range(12)] for s in range(3)]
        slots = rotations(groups)
        self.assertEqual(len(slots), 15)
        self.assertEqual(slots, rotations(groups))
        for blocks in slots:
            self.assertEqual({b["condition"] for b in blocks}, set("ABC"))
            self.assertEqual(len({i for b in blocks for i in b["codes"]}), 36)
        for index in range(3):
            self.assertEqual(Counter(s[index]["condition"] for s in slots), dict(A=5,B=5,C=5))
        self.assertEqual(set(Counter((b["condition"], b["set"]) for s in slots for b in s).values()), {5})
