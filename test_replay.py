# Copyright (c) 2026 Hieu Phuoc Truong
# SPDX-License-Identifier: MIT
# See LICENSE-MIT for the applicable notice.

"""Check registered decision boundaries using synthetic scalar examples."""

import unittest

from replay import assess, point_estimate, relative


class Boundaries(unittest.TestCase):
    def test_strict_utility_and_zero(self):
        self.assertEqual(relative((0.0, 1.0), 0.0), "unresolved")
        self.assertEqual(relative((-1.0, 0.0), 0.0), "unresolved")
        self.assertEqual(relative((0.1, 1.0), 1.0), "unresolved")
        self.assertEqual(relative((1.0, 1.1), 1.0), "unresolved")

    def test_asymmetric_exploratory_rule(self):
        positive = [(0.01, 0.5)] * 4
        self.assertEqual(assess("EXP021A", 1, (0.01, 2), positive, 1)["screens"],
                         ["PASS", "PASS"])
        self.assertEqual(assess("EXP021A", 1, (0, 2), [(-0.1, 0)] + positive[1:], 1)["screens"],
                         ["INCONCLUSIVE", "FAIL"])

    def test_attribution_waits_for_utility(self):
        for study in ("EXP025A", "EXP027A"):
            self.assertEqual(assess(study, 0.4, (0.1, 0.9), [(0.1, 0.5)] * 2, 1),
                             {"direction": "above", "utility": "below", "attribution": "unresolved"})

    def test_point_units_and_unequal_denominators(self):
        data = {"candidate_hits": 1, "candidate_queries": 100,
                "comparator_hits": 3, "comparator_queries": 200}
        self.assertEqual(point_estimate(data, (100, 200)), -0.5)
        with self.assertRaisesRegex(ValueError, "denominator"):
            point_estimate(data, (100, 100))


if __name__ == "__main__":
    unittest.main()
