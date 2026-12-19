import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from importlib.util import find_spec


@unittest.skipUnless(find_spec("matplotlib"), "install explanation extras")
class FigureTests(unittest.TestCase):
    def test_synthetic_plot_and_no_overwrite(self):
        from src.stability.figure import plot
        metrics = {k: {"shap": [.8, .7, .9], "lime": [.6, .5, .7]}
                   for k in ["jaccard", "order", "sign"]}
        mock = {"intervals": metrics, "overall": {"cases": 32}}
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"check.png"
            plot({"fixed": mock, "refit": mock}, path)
            self.assertTrue(path.read_bytes().startswith(b"\x89PNG"))
            with self.assertRaises(FileExistsError):
                plot({}, path)
