"""Tests for router evaluation metric definitions."""

import unittest

from routellm.analysis.evaluate_routers import (
    _cpt_exact,
    _cpt_interpolated,
    _decile_mean_apgr,
    _relative_improvement,
    _trapezoidal_apgr,
)
from routellm.models import RoutedCurvePoint


class RouterEvaluationMetricsTest(unittest.TestCase):
    """Pin paper-aligned APGR, improvement, and CPT behavior."""

    def test_trapezoidal_apgr_differs_from_legacy_decile_mean(self) -> None:
        """A random-like linear PGR curve should have AUC 0.50, not 0.55."""
        exact_points = [(index / 10, index / 10) for index in range(0, 11)]
        curve_rows = [
            RoutedCurvePoint(
                dataset="test",
                router_name="random",
                training_variant="none",
                weak_model="weak",
                strong_model="strong",
                target_strong_call_rate=index / 10,
                strong_call_rate=index / 10,
                routed_accuracy=0.0,
                weak_accuracy=0.0,
                strong_accuracy=1.0,
                pgr=index / 10,
                num_samples=10,
            )
            for index in range(0, 11)
        ]

        self.assertAlmostEqual(_trapezoidal_apgr(exact_points), 0.5)
        self.assertAlmostEqual(_decile_mean_apgr(curve_rows), 0.55)

    def test_relative_improvement_uses_random_apgr_denominator(self) -> None:
        """Improvement over random should be relative, not absolute delta."""
        self.assertAlmostEqual(_relative_improvement(0.61, 0.50), 0.22)

    def test_cpt_interpolation_keeps_exact_cpt_available(self) -> None:
        """Interpolated CPT should cross between ranked exact points."""
        exact_points = [(0.0, 0.0), (0.2, 0.4), (0.4, 0.8)]

        self.assertEqual(_cpt_exact(exact_points, 0.5), (0.4, 0.8))
        self.assertAlmostEqual(_cpt_interpolated(exact_points, 0.5), 0.25)


if __name__ == "__main__":
    unittest.main()
