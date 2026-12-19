import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src.flows import FEATURES, demo, prepare, partitions, matrices
from src.e1 import run


class PilotTests(unittest.TestCase):
    def test_duplicates_and_leakage(self):
        raw = demo()
        raw["Source IP"] = raw["Label"]
        raw[" Source Port"] = 42
        rows = prepare(pd.concat([raw, raw.iloc[:1]]), "%Y-%m-%d %H:%M:%S")
        self.assertEqual(len(rows), len(raw))
        train, val, _ = partitions(rows)
        x, z = matrices(rows, train, val)
        self.assertEqual(list(x), FEATURES)
        self.assertTrue(np.isfinite(z).all().all())

    def test_time_and_ties(self):
        raw = demo()
        raw.loc[69:71, "Timestamp"] = raw.loc[69, "Timestamp"]
        rows = prepare(raw.sample(frac=1, random_state=2), "%Y-%m-%d %H:%M:%S")
        parts = partitions(rows)
        self.assertTrue((np.stack(parts).sum(axis=0) == 1).all())
        for label in rows.Label.unique():
            dates = [rows.loc[m & (rows.Label == label), "Timestamp"] for m in parts]
            self.assertLess(dates[0].max(), dates[1].min())
            self.assertLess(dates[1].max(), dates[2].min())

    def test_invalid_inputs(self):
        for frame in [demo().drop(columns="Timestamp"), demo().assign(Timestamp="bad"),
                      demo().assign(Label="BENIGN"), demo().assign(Label="")]:
            with self.assertRaises(ValueError):
                prepare(frame, "%Y-%m-%d %H:%M:%S")
        with self.assertRaises(ValueError):
            partitions(prepare(demo().assign(Timestamp="2017-01-01 00:00:00"),
                               "%Y-%m-%d %H:%M:%S"))

    def test_median_uses_only_train(self):
        rows = prepare(demo(), "%Y-%m-%d %H:%M:%S")
        train, val, test = partitions(rows)
        rows.loc[train, FEATURES[0]] = 5.
        rows.loc[val | test, FEATURES[0]] = 100.
        rows.loc[rows[val].index[0], FEATURES[0]] = np.nan
        _, z = matrices(rows, train, val)
        self.assertEqual(z.iloc[0, 0], 5.)

    def test_demo_and_csv(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = run([], root / "a")
            self.assertEqual(a["source"], "synthetic")
            self.assertEqual(set(a["validation"]), {"LightGBM", "RandomForest"})
            self.assertNotIn("test_metrics", a)
            path = root / "flows.csv"
            demo().to_csv(path, index=False)
            b = run([path], root / "b", "%Y-%m-%d %H:%M:%S")
            self.assertEqual(a["split_sha256"], b["split_sha256"])
            self.assertTrue((root / "b" / "manifest.json").exists())
            with self.assertRaises(FileExistsError):
                run([], root / "a")


class ReleaseTests(unittest.TestCase):
    def test_release_clocks(self):
        from src.cic2017 import capture_time
        raw = pd.Series(["03/07/2017 08:55:58", "03/07/2017 01:04:01", "03/07/2017 12:04:01"])
        self.assertEqual(list(capture_time(raw, "Monday").dt.hour), [8, 13, 12])
        self.assertEqual(capture_time(pd.Series(["7/7/2017 3:30"]), "Friday")[0].hour, 15)
        for value in ("7/7/2017 6:30", "6/7/2017 8:30"):
            with self.assertRaises(ValueError):
                capture_time(pd.Series([value]), "Friday")

    def test_whole_blocks_with_three_rare_times(self):
        raw = demo()
        raw.loc[200:, "Timestamp"] = np.repeat(
            ["2017-07-05 10:40:00", "2017-07-05 10:41:00", "2017-07-05 10:42:00"], [38, 38, 24])
        rows = prepare(raw, "%Y-%m-%d %H:%M:%S")
        self.assertEqual([int((m & rows.Label.eq("example-B")).sum())
                          for m in partitions(rows)], [38, 38, 24])

    def test_wrong_archive_rejected(self):
        from src.cic2017 import load_archive
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "wrong.zip"
            path.write_bytes(b"wrong version")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_archive(path)


class AuditTests(unittest.TestCase):
    def test_time_order_and_flow_reuse(self):
        from src.audit import summarize
        m = pd.DataFrame(dict(label=["A"]*4, partition=["train","validation","validation","test"],
                              key=["x","x","y","z"], t=[1,2,2,3]))
        self.assertEqual(summarize(m)["reused_validation_rows"], 1)
        m.loc[0,"t"] = 2
        with self.assertRaises(ValueError):
            summarize(m)
