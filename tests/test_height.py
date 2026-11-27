"""Independent invariants and analytic limits, without external software."""

import math
import unittest
import numpy as np
from scipy import stats
from pyrft import ec_densities, height_probability, height_threshold


class HeightTests(unittest.TestCase):
    def test_normal_zero_density(self):
        rho = ec_densities(0)
        self.assertEqual(rho[0], 0.5)
        self.assertEqual(rho[2], 0)
        self.assertAlmostEqual(rho[1], math.sqrt(4 * math.log(2)) / (2 * math.pi))

    def test_t_converges_to_gaussian(self):
        np.testing.assert_allclose(
            ec_densities(4, "T", 1e7), ec_densities(4), rtol=2e-5
        )

    def test_probability_monotonic_on_high_branch(self):
        p = [height_probability(u, [1, 20, 100, 500])["p_rft"] for u in [3, 4, 5, 6]]
        self.assertTrue(all(a > b for a, b in zip(p, p[1:])))

    def test_more_resels_increases_probability(self):
        self.assertLess(
            height_probability(5, [1, 2, 10, 50])["p_rft"],
            height_probability(5, [1, 20, 100, 500])["p_rft"],
        )

    def test_inverse_roundtrip(self):
        for stat, df in [("Z", None), ("T", 5), ("T", 120)]:
            u = height_threshold(0.05, [1, 20, 100, 500], stat, df)["threshold_rft"]
            self.assertAlmostEqual(
                height_probability(u, [1, 20, 100, 500], stat, df)["p_rft"],
                0.05,
                places=10,
            )

    def test_bonferroni_selection(self):
        out = height_threshold(0.05, [1, 200, 20000, 1e6], voxels=1000, method="spm")
        self.assertEqual(out["method"], "bonferroni")
        self.assertAlmostEqual(out["threshold"], stats.norm.ppf(1 - 0.05 / 1000))

    def test_point_exception(self):
        out = height_probability(3, [1], voxels=1, method="spm")
        self.assertEqual(out["method"], "rft")
        self.assertNotEqual(out["p_rft"], out["p_bonferroni"])

    def test_unreachable_low_df_threshold(self):
        with self.assertRaises(ValueError):
            height_threshold(0.05, [1, 20, 100, 500], "T", 3)

    def test_padded_point_uses_bonferroni(self):
        self.assertEqual(
            height_probability(8, [1, 0, 0, 0], voxels=1, method="spm")["method"],
            "bonferroni",
        )

    def test_rft_default_does_not_select_bonferroni(self):
        result = height_threshold(0.05, [1, 200, 20000, 1e6], voxels=1000)
        self.assertEqual(result["method"], "rft")
        self.assertEqual(result["threshold"], result["threshold_rft"])

    def test_probability_method_is_explicit(self):
        args = dict(u=5, resels=[1, 200, 20000, 1e6], voxels=1000)
        default = height_probability(**args)
        selected = height_probability(**args, method="spm")
        self.assertEqual(default["method"], "rft")
        self.assertEqual(selected["method"], "bonferroni")
        self.assertLess(selected["p_fwe"], default["p_fwe"])

    def test_method_validation(self):
        with self.assertRaises(ValueError):
            height_threshold(0.05, [1, 20, 100, 500], method="spm")
        with self.assertRaises(ValueError):
            height_probability(5, [1, 20, 100, 500], method="unknown")

    def test_outputs_are_json_serializable(self):
        import json

        json.dumps(height_probability(5, [1, 20, 100, 500]), allow_nan=False)
        json.dumps(height_threshold(0.05, [1, 20, 100, 500]), allow_nan=False)

    def test_invalid_inputs(self):
        for call in [
            lambda: ec_densities(3, "F"),
            lambda: ec_densities(3, "T", 1),
            lambda: ec_densities(-1),
            lambda: height_probability(3, [0, 0]),
            lambda: height_probability(3, [1], voxels=1.5),
            lambda: height_threshold(0.5, [1, 20, 100, 500]),
        ]:
            with self.assertRaises(ValueError):
                call()


if __name__ == "__main__":
    unittest.main()
