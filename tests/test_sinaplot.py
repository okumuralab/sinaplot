import unittest

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import PathCollection, PolyCollection

from sinaplot import sinaplot


def polygon_area(vertices):
    x = vertices[:, 0]
    y = vertices[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


class SinaPlotTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_returns_axes_and_labels(self):
        data = pd.DataFrame({"group": ["b", "a", "b"], "value": [1.0, 2.0, 3.0]})
        fig, ax = plt.subplots()
        result = sinaplot("group", "value", data, violin=False, ax=ax, random_seed=1)

        self.assertIs(result, ax)
        self.assertEqual([tick.get_text() for tick in ax.get_xticklabels()], ["b", "a"])
        self.assertEqual(ax.get_xlabel(), "group")
        self.assertEqual(ax.get_ylabel(), "value")

    def test_order_and_ordered_categorical(self):
        data = pd.DataFrame(
            {
                "group": pd.Categorical(
                    ["middle", "first", "last"],
                    categories=["first", "middle", "last"],
                    ordered=True,
                ),
                "value": [1.0, 2.0, 3.0],
            }
        )
        ax = sinaplot("group", "value", data, violin=False, random_seed=1)
        self.assertEqual(
            [tick.get_text() for tick in ax.get_xticklabels()],
            ["first", "middle", "last"],
        )

        ax = sinaplot(
            "group",
            "value",
            data,
            violin=False,
            order=["last", "first"],
            random_seed=1,
        )
        self.assertEqual([tick.get_text() for tick in ax.get_xticklabels()], ["last", "first"])

    def test_filters_missing_and_infinite_values(self):
        data = pd.DataFrame(
            {
                "group": ["a", "a", "b", None, "b"],
                "value": [1.0, np.nan, np.inf, 2.0, 3.0],
            }
        )
        ax = sinaplot("group", "value", data, violin=False, random_seed=1)
        points = [item for item in ax.collections if isinstance(item, PathCollection)]
        self.assertEqual(sum(len(item.get_offsets()) for item in points), 2)

    def test_violin_areas_are_proportional_to_group_sizes(self):
        rng = np.random.default_rng(4)
        data = pd.DataFrame(
            {
                "group": np.repeat(["small", "large"], [40, 80]),
                "value": np.r_[rng.normal(0, 1, 40), rng.normal(1, 1.8, 80)],
            }
        )
        ax = sinaplot("group", "value", data, random_seed=2)
        violins = [item for item in ax.collections if isinstance(item, PolyCollection)]
        self.assertEqual(len(violins), 2)
        areas = [polygon_area(item.get_paths()[0].vertices) for item in violins]
        self.assertAlmostEqual(areas[1] / areas[0], 2.0, places=5)

    def test_even_jitter_is_reproducible_and_stays_inside_envelope(self):
        values = np.linspace(-2, 2, 30)
        data = pd.DataFrame({"group": "a", "value": values})

        _, first_axes = plt.subplots()
        ax1 = sinaplot(
            "group",
            "value",
            data,
            violin=False,
            jitter_method="even",
            random_seed=5,
            ax=first_axes,
        )
        offsets1 = ax1.collections[0].get_offsets().copy()
        _, second_axes = plt.subplots()
        ax2 = sinaplot(
            "group",
            "value",
            data,
            violin=False,
            jitter_method="even",
            random_seed=5,
            ax=second_axes,
        )
        offsets2 = ax2.collections[0].get_offsets().copy()

        np.testing.assert_allclose(offsets1, offsets2)
        self.assertTrue(np.all(np.abs(offsets1[:, 0]) <= 0.4 + 1e-12))

    def test_constant_and_singleton_groups(self):
        data = pd.DataFrame({"group": ["constant", "constant", "single"], "value": [2.0, 2.0, 5.0]})
        ax = sinaplot(
            "group",
            "value",
            data,
            jitter_method="even",
            random_seed=3,
        )
        points = [item for item in ax.collections if isinstance(item, PathCollection)]
        self.assertEqual(sum(len(item.get_offsets()) for item in points), 3)

    def test_invalid_inputs(self):
        data = pd.DataFrame({"group": ["a"], "value": [1.0]})
        with self.assertRaisesRegex(ValueError, "max_width"):
            sinaplot("group", "value", data, max_width=0)
        with self.assertRaisesRegex(ValueError, "jitter_method"):
            sinaplot("group", "value", data, jitter_method="center")
        with self.assertRaises(KeyError):
            sinaplot("missing", "value", data)
        with self.assertRaisesRegex(ValueError, "No finite observations"):
            sinaplot("group", "value", pd.DataFrame({"group": ["a"], "value": [np.inf]}))


if __name__ == "__main__":
    unittest.main()
