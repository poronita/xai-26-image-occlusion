"""Sanity checks. Run with: python -m unittest -v"""
import unittest

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

from experiment import *


class Checks(unittest.TestCase):
    def test_only_the_used_pixel_lights_up(self):
        def prob(Z):
            p = Z[:, 0] / 16.0
            return np.column_stack([1 - p, p])
        heat = occlusion_map(prob, np.full(64, 16.0), 1)
        self.assertEqual(np.unravel_index(heat.argmax(), heat.shape), (0, 0))

    def test_run_gives_a_finite_table(self):
        table, _ = run()
        self.assertGreater(len(table), 0)
        numbers = table.select_dtypes("number").to_numpy(dtype=float)
        self.assertTrue(np.isfinite(numbers).all())


if __name__ == "__main__":
    unittest.main()
