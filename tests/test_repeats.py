import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from src.repeats import check_rows, read_panel, schedule


class RepeatTests(unittest.TestCase):
    def test_change_one_seed_and_share_anchor(self):
        runs = list(schedule())
        self.assertEqual(len(runs), 19)
        self.assertEqual(runs[:10], [(17, i) for i in range(17, 27)])
        self.assertEqual(runs[10:], [(i, 17) for i in range(18, 27)])

    def test_keep_outcome_and_background_indices_aligned(self):
        ids = {"background": [0], "panel": [2, 3], "review_pool": [4]}
        tr, val = pd.Index([0, 1]), pd.Index([2, 3, 4])
        check_rows(ids, tr, val)
        for k, new in [("panel", [3, 3]), ("panel", [2, 4]),
                       ("background", [2]), ("panel", [2, 5]), ("review_pool", [5])]:
            with self.subTest(k=k), self.assertRaises(ValueError):
                check_rows({**ids, k: new}, tr, val)

    def test_no_partial_input_or_changed_panel(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                read_panel(folder)
            (folder / "panel.csv").write_text("row\n1\n")
            with patch("src.repeats.FINGERPRINTS", {"panel": "incorrect"}):
                with self.assertRaisesRegex(ValueError, "panel"):
                    read_panel(folder)
