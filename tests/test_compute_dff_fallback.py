import unittest
from unittest import mock

import numpy as np

import show4dbrain


class TestComputeDffFallback(unittest.TestCase):
    def test_mean_and_median_match_scipy_when_scipy_unavailable(self):
        trace = np.array([10.0, 12.0, 40.0, 14.0, 11.0, 13.0, 50.0, 15.0])
        expected_mean = show4dbrain.compute_dff(trace, window=3, method="mean")
        expected_median = show4dbrain.compute_dff(trace, window=3, method="median")

        with mock.patch.object(show4dbrain, "_HAVE_SCIPY", False):
            fallback_mean = show4dbrain.compute_dff(trace, window=3, method="mean")
            fallback_median = show4dbrain.compute_dff(trace, window=3, method="median")
            fallback_other = show4dbrain.compute_dff(trace, window=3, method="unknown")

        np.testing.assert_allclose(fallback_mean, expected_mean)
        np.testing.assert_allclose(fallback_median, expected_median)
        np.testing.assert_allclose(fallback_other, expected_mean)


if __name__ == "__main__":
    unittest.main()
