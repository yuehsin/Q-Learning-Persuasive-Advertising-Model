import math
import unittest

import numpy as np

from persuasive_ads.economics import (
    EconomicParams,
    analytical_case_i,
    analytical_case_ii_1,
    analytical_case_ii_2,
    make_positive_grid,
)


class EconomicsTests(unittest.TestCase):
    def test_case_i_matches_known_closed_form_result(self):
        result = analytical_case_i(EconomicParams(), min_advertising=0.01)

        self.assertTrue(math.isclose(result.price, 6.0))
        self.assertTrue(math.isclose(result.advertising, 1.85185, rel_tol=1e-4))
        self.assertGreater(result.total_profit, 0)

    def test_stackelberg_closed_form_benchmarks_are_positive(self):
        params = EconomicParams()
        case_ii_1 = analytical_case_ii_1(params, min_advertising=0.01)
        case_ii_2 = analytical_case_ii_2(params, min_advertising=0.01)

        self.assertTrue(math.isclose(case_ii_1.wholesale_price, 4.0))
        self.assertTrue(math.isclose(case_ii_1.price, 12.0))
        self.assertGreater(case_ii_1.supplier_profit, 0)
        self.assertGreater(case_ii_1.retailer_profit, 0)

        self.assertTrue(math.isclose(case_ii_2.wholesale_price, 6.0))
        self.assertTrue(math.isclose(case_ii_2.price, 18.0))
        self.assertGreater(case_ii_2.supplier_profit, 0)
        self.assertGreater(case_ii_2.retailer_profit, 0)

    def test_positive_grid_rejects_zero_or_negative_actions(self):
        with self.assertRaises(ValueError):
            make_positive_grid(0.0, 1.0, 10)

        grid = make_positive_grid(0.01, 1.0, 10)
        self.assertTrue(np.all(grid > 0))
        self.assertTrue(math.isclose(float(grid[0]), 0.01))


if __name__ == "__main__":
    unittest.main()
