"""망각곡선 수학 계산 테스트."""

from __future__ import annotations

import unittest

import numpy as np

from forgetting_model import (
    apply_reviews,
    calculate_review_changes,
    calculate_s_values,
    make_review_curve_path,
    total_retention,
)


class ForgettingModelTest(unittest.TestCase):
    def setUp(self) -> None:
        self.initial_memory = 100.0
        self.times = [1.0, 3.0, 7.0]
        self.scores = [88.0, 70.0, 52.0]
        self.review_times = [1.0, 3.0, 7.0]
        self.review_weight = 0.6
        self.forgetting_rate = float(
            calculate_s_values(self.initial_memory, self.times, self.scores).mean()
        )

    def test_example_forgetting_rate(self) -> None:
        self.assertAlmostEqual(self.forgetting_rate, 0.11338102875394764)

    def test_reviews_raise_memory(self) -> None:
        changes = calculate_review_changes(
            self.initial_memory,
            self.forgetting_rate,
            self.review_times,
            self.review_weight,
        )
        self.assertEqual(len(changes), 3)
        self.assertTrue(all(change.after > change.before for change in changes))

    def test_exact_integral_matches_numerical_integral(self) -> None:
        dense_times = np.linspace(0.0, 14.0, 200_001)
        dense_values = apply_reviews(
            dense_times,
            self.initial_memory,
            self.forgetting_rate,
            self.review_times,
            self.review_weight,
        )
        exact_total = total_retention(
            14.0,
            self.initial_memory,
            self.forgetting_rate,
            self.review_times,
            self.review_weight,
        )
        numerical_total = float(np.trapezoid(dense_values, dense_times))
        self.assertAlmostEqual(exact_total, numerical_total, delta=0.02)

    def test_review_at_end_is_visible_in_curve_path(self) -> None:
        path_times, path_values = make_review_curve_path(
            14.0,
            self.initial_memory,
            self.forgetting_rate,
            [*self.review_times, 14.0],
            self.review_weight,
        )
        self.assertEqual(int(np.isclose(path_times, 14.0).sum()), 2)
        self.assertGreater(path_values[-1], path_values[-2])


if __name__ == "__main__":
    unittest.main()

