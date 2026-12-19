import unittest

import numpy as np

from src.stability.displays import display, compare_case, select


class DisplayTests(unittest.TestCase):
    def test_group_cancellation_and_fixed_signed_values(self):
        fixed = np.array([.1, .3, -.2, 0, 0, 0, 0, 0])
        panel = np.tile(-fixed, (5, 1))
        d = display(fixed, panel, True, 0)
        self.assertAlmostEqual(sum(d["values"]), .2)
        self.assertEqual(d["members"], [0, 1, 2])
        self.assertEqual(d["entries"], 2)
        self.assertAlmostEqual(d["retained"], 1)
        self.assertAlmostEqual(d["net_fraction"], 1/3)

    def test_zero_and_empty_are_explicit(self):
        panel = np.zeros((10, 8))
        d = compare_case(panel, 0., 0., False, .5)
        self.assertEqual(d["entries"], 0)
        self.assertIsNone(d["retained"])
        self.assertIsNone(d["overlap"])
        self.assertEqual(display(panel[0], panel, False, None)["entries"], 5)

    def test_penalty_and_first_second_halves(self):
        a = np.zeros((10, 8))
        a[:5, 1], a[5:, 2] = .5, .5
        d = compare_case(a, .1, .6, False, 0.)
        self.assertEqual(d["overlap"], 0.)
        self.assertAlmostEqual(d["error"], 0.)
        self.assertEqual(d["indices"], [1, 2])
        self.assertEqual(compare_case(a, .1, .6, False, 1.)["entries"], 0)

    def test_fidelity_gate_distinctness_and_ties(self):
        def item(**kw):
            return dict(overall=dict(retained=.9, error=.1, overlap=1., entries=5) | kw,
                        grouped=False, penalty=0., distinct_cases=1)
        opts = {"standard": item(), "worse": item(error=.11),
                "copy": item() | {"distinct_cases": 0}}
        self.assertIsNone(select(opts))
        opts.update(group=item() | {"grouped": True}, short=item(entries=4),
                    high=item(entries=4) | {"penalty": .5})
        self.assertEqual(select(opts), "short")
