from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from src import replication as check


class ValidationChecks(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(io.StringIO()))
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cic, self.unsw = self.root / "first", self.root / "second"
        self.cfg = json.loads(Path("configs/e1-v1.json").read_text(encoding="utf-8"))
        for key, source, folder in (("cic", "CICIDS2017", self.cic),
                                    ("unsw", "UNSW-NB15", self.unsw)):
            folder.mkdir()
            body = (key + " private row sentinel\n").encode()
            (folder / "membership.csv").write_bytes(body)
            spec = self.cfg[key]
            spec["split_sha256"] = hashlib.sha256(body).hexdigest()
            report = dict(source=source, dirty=False, commit="a"*40, threshold=0.5,
                          python="3.13.0", system="Darwin", packages=self.cfg["packages"],
                          parameters=dict(n_estimators=100, n_jobs=1, random_state=17),
                          created_utc="2026-01-01T00:00:00+00:00", features=spec["features"],
                          split_sha256=spec["split_sha256"], extra="private row sentinel",
                          validation={m: dict(confusion_tn_fp_fn_tp=[3, 1, 2, 4], f1=8/11,
                                              recall=4/6, fpr=1/4, median_batch_us_per_flow=7)
                                      for m in self.cfg["models"]})
            if key == "cic":
                report.update(inputs=[dict(file="private.zip", sha256=spec["sha256"])],
                              counts=dict(train={"BENIGN": 5}, validation={"BENIGN": 4, "A": 6},
                                          test={"A": 1}))
            else:
                report.update(inputs_sha256=spec["sha256"], counts=dict(fit=5, validation=10),
                              split=dict(method="GroupShuffleSplit", **spec["group_shuffle"]),
                              families=dict(fit={"Normal": 5}, validation={"Normal": 4, "A": 6}))
            self.save(folder, report)

    def save(self, folder, report):
        (folder / "manifest.json").write_text(json.dumps(report), encoding="utf-8")

    def read(self, folder):
        return json.loads((folder / "manifest.json").read_text(encoding="utf-8"))

    def snapshot(self):
        return check.snapshot(self.cic, self.unsw, self.cfg)

    def repeat(self):
        for folder in (self.cic, self.unsw):
            d = self.read(folder)
            d.update(created_utc="2026-01-02T00:00:00+00:00", commit="b"*40,
                     system="Windows", python="3.13.9")
            d["validation"]["RandomForest"]["median_batch_us_per_flow"] = 20
            self.save(folder, d)
        return self.snapshot()

    def test_portable_summary_and_repeat(self):
        old, new = self.snapshot(), self.repeat()
        self.assertEqual(check.differences(old, new), [])
        self.assertNotIn("private", json.dumps(old))
        self.assertNotIn("median_batch", json.dumps(old))
        self.assertEqual(old["datasets"]["cic"]["rows"], {"fit": 5, "validation": 10})
        self.assertEqual(old["datasets"]["unsw"]["confusion"]["LightGBM"], [3, 1, 2, 4])

    def test_same_run_is_not_a_repeat_even_if_reserialized(self):
        old = self.snapshot()
        p = self.unsw / "manifest.json"
        p.write_text(json.dumps(self.read(self.unsw), indent=2), encoding="utf-8")
        self.assertRaisesRegex(ValueError, "reused", check.differences, old, self.snapshot())

    def test_changed_matrix_identifies_dataset_and_detector(self):
        old = self.snapshot()
        self.repeat()
        d = self.read(self.unsw)
        d["validation"]["LightGBM"].update(confusion_tn_fp_fn_tp=[4, 0, 2, 4],
                                           f1=0.8, recall=4/6, fpr=0)
        self.save(self.unsw, d)
        self.assertEqual(check.differences(old, self.snapshot()), ["unsw.LightGBM"])

    def test_membership_checked_against_file_and_config(self):
        path = self.cic / "membership.csv"
        path.write_bytes(b"different")
        self.assertRaisesRegex(ValueError, "membership", self.snapshot)
        d = self.read(self.cic)
        d["split_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        self.save(self.cic, d)
        self.assertRaisesRegex(ValueError, "membership", self.snapshot)

    def test_bad_provenance_and_changed_protocol(self):
        for folder in (self.cic, self.unsw):
            original = self.read(folder)
            for field, value in (("source", "synthetic"), ("dirty", True), ("dirty", None),
                                 ("commit", None), ("threshold", 0.7), ("packages", {}),
                                 ("parameters", {}), ("features", []), ("python", "3.12.0")):
                with self.subTest(field=field, run=folder), self.assertRaises(ValueError):
                    self.save(folder, dict(original, **{field: value}))
                    self.snapshot()
            self.save(folder, original)
        self.cfg["score_test"] = True
        self.assertRaises(ValueError, self.snapshot)

    def test_swapped_files_split_or_input(self):
        self.assertRaises(ValueError, check.snapshot, self.unsw, self.cic, self.cfg)
        for folder, key in ((self.cic, "inputs"), (self.unsw, "inputs_sha256"), (self.unsw, "split")):
            original = self.read(folder)
            self.save(folder, dict(original, **{key: {}}))
            self.assertRaises(ValueError, self.snapshot)
            self.save(folder, original)

    def test_corrupt_metrics_and_wrong_margins(self):
        for key, value in (("recall", 0.99), ("fpr", True), ("f1", float("nan")),
                           ("confusion_tn_fp_fn_tp", [1, 3, 4, 2]),
                           ("confusion_tn_fp_fn_tp", [3, True, 2, 4]),
                           ("confusion_tn_fp_fn_tp", [4, 0, 1, 4])):
            with self.subTest(field=key), self.assertRaises(ValueError):
                d = self.read(self.cic)
                original = self.read(self.cic)
                d["validation"]["RandomForest"][key] = value
                self.save(self.cic, d)
                try:
                    self.snapshot()
                finally:
                    self.save(self.cic, original)

    def test_reference_digest_and_output_protection(self):
        path = self.root / "reference.json"
        old = self.snapshot()
        check.write_new(path, old)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        self.assertEqual(check.load_reference(path, digest), old)
        self.assertRaises(FileExistsError, check.write_new, path, self.repeat())
        path.write_bytes(b"{}")
        self.assertRaisesRegex(ValueError, "digest", check.load_reference, path, digest)

    def test_cli_creates_local_receipt_only_for_new_clean_runs(self):
        out = self.root / "receipts"
        args = [str(self.cic), str(self.unsw)]
        rev = {"commit": "b"*40, "dirty": False}
        self.assertEqual(check.main([*args, "--export"], out, rev, self.cfg), 0)
        ref, = out.glob("*.json")
        compare = [*args, "--compare", str(ref), "--sha256", hashlib.sha256(ref.read_bytes()).hexdigest()]
        self.repeat()
        for bad in (dict(rev, dirty=True), dict(rev, commit="c"*40)):
            with self.assertRaises(ValueError):
                check.main(compare, out, bad, self.cfg)
        self.assertEqual(len(list(out.glob("*.json"))), 1)
        self.assertEqual(check.main(compare, out, rev, self.cfg), 0)
        receipt, = [p for p in out.glob("*.json") if p != ref]
        result = json.loads(receipt.read_bytes())
        self.assertEqual(result["differences"], [])
        self.assertEqual(result["reference_sha256"], compare[-1])
        self.assertNotIn("private", json.dumps(result))

    def test_comparison_keeps_discrepancy_receipt_and_returns_failure(self):
        rev = {"commit": "b"*40, "dirty": False}
        ref = self.root / "old.json"
        check.write_new(ref, self.snapshot())
        self.repeat()
        d = self.read(self.cic)
        d["validation"]["RandomForest"].update(confusion_tn_fp_fn_tp=[4, 0, 0, 6],
                                               f1=1, recall=1, fpr=0)
        self.save(self.cic, d)
        args = [str(self.cic), str(self.unsw), "--compare", str(ref),
                "--sha256", hashlib.sha256(ref.read_bytes()).hexdigest()]
        out = self.root / "comparison"
        self.assertEqual(check.main(args, out, rev, self.cfg), 1)
        receipt, = out.glob("*.json")
        self.assertEqual(json.loads(receipt.read_bytes())["differences"], ["cic.RandomForest"])

    def test_invalid_workers_and_fitting_counts(self):
        for key, value in (("n_jobs", True), ("random_state", 19)):
            d = self.read(self.cic)
            original = self.read(self.cic)
            d["parameters"][key] = value
            self.save(self.cic, d)
            with self.subTest(parameter=key), self.assertRaises(ValueError):
                self.snapshot()
            self.save(self.cic, original)
        original["counts"]["train"]["BENIGN"] = -1
        self.save(self.cic, original)
        self.assertRaises(ValueError, self.snapshot)

    def test_comparison_rejects_different_partition_size_or_config(self):
        old, new = self.snapshot(), self.repeat()
        new["datasets"]["cic"]["rows"]["fit"] += 1
        self.assertRaisesRegex(ValueError, "partition", check.differences, old, new)
        new["config_sha256"] = "0"*64
        self.assertRaisesRegex(ValueError, "configuration", check.differences, old, new)
