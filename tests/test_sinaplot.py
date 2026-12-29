import unittest
from unittest.mock import Mock, patch

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import PathCollection, PolyCollection
from matplotlib.colors import to_rgba
from scipy.stats import gaussian_kde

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

    def test_swapping_columns_transposes_points_and_violins(self):
        data = pd.DataFrame({"group": ["a"] * 5 + ["b"] * 3, "value": [1, 2, 2, 3, 5, 3, 4, 6]})
        for method in ("random", "even"):
            with self.subTest(method=method):
                # Swap the display dimensions too: even jitter uses pixel distances.
                vertical = plt.figure(figsize=(6, 3)).add_axes([0.1, 0.1, 0.8, 0.8])
                horizontal = plt.figure(figsize=(3, 6)).add_axes([0.1, 0.1, 0.8, 0.8])
                options = dict(data=data, order=["b", "a"], jitter_method=method, random_seed=4)
                sinaplot("group", "value", ax=vertical, **options)
                sinaplot("value", "group", ax=horizontal, **options)

                self.assertEqual(horizontal.get_xlabel(), "value")
                self.assertEqual(horizontal.get_ylabel(), "group")
                self.assertEqual([t.get_text() for t in horizontal.get_yticklabels()], ["b", "a"])
                self.assertEqual(horizontal.get_ylim(), (1.5, -0.5))
                self.assertEqual(horizontal.get_xlim(), vertical.get_ylim())
                self.assertEqual(len(horizontal.collections), 4)
                for v, h in zip(vertical.collections, horizontal.collections, strict=True):
                    if isinstance(v, PathCollection):
                        np.testing.assert_allclose(h.get_offsets(), v.get_offsets()[:, ::-1])
                    else:
                        np.testing.assert_allclose(
                            h.get_paths()[0].vertices, v.get_paths()[0].vertices[:, ::-1]
                        )

    def test_horizontal_constant_groups_and_fixed_limits(self):
        data = pd.DataFrame(
            {
                "group": pd.Categorical([1, 1, 2, 2, None], categories=[2, 1], ordered=True),
                "value": [2.0, 2.0, 5.0, np.inf, 4.0],
            }
        )
        _, ax = plt.subplots()
        ax.set_xlim(0, 10)
        sinaplot("value", "group", data, ax=ax)
        self.assertEqual(ax.get_xlim(), (0, 10))
        self.assertEqual([t.get_text() for t in ax.get_yticklabels()], ["2", "1"])
        np.testing.assert_allclose(ax.collections[0].get_segments()[0], [[5, -0.2], [5, 0.2]])
        np.testing.assert_allclose(ax.collections[2].get_segments()[0], [[2, 0.6], [2, 1.4]])

    def test_two_numeric_columns_keep_vertical_orientation(self):
        data = pd.DataFrame({"group": [2, 1, 2], "value": [1, 2, 3]})
        ax = sinaplot("group", "value", data, violin=False)
        self.assertEqual([t.get_text() for t in ax.get_xticklabels()], ["2", "1"])
        np.testing.assert_array_equal(ax.collections[0].get_offsets()[:, 1], [1, 3])

    def test_explicit_orient_with_numeric_labels(self):
        data = pd.DataFrame({"group": [2, 1, 2], "value": [1, 2, 3]})
        for orient in ("v", "x", "h", "y"):
            with self.subTest(orient=orient):
                horizontal = orient in ("h", "y")
                x, y = ("value", "group") if horizontal else ("group", "value")
                _, ax = plt.subplots()
                sinaplot(x, y, data, orient=orient, violin=False, ax=ax)
                ticks = ax.get_yticklabels() if horizontal else ax.get_xticklabels()
                self.assertEqual([t.get_text() for t in ticks], ["2", "1"])
                values = ax.collections[0].get_offsets()[:, 0 if horizontal else 1]
                np.testing.assert_array_equal(values, [1, 3])

    def test_borderless_disks_and_alpha_without_mean(self):
        data = pd.DataFrame({"group": "a", "value": [1, 2, 3]})
        ax = sinaplot("group", "value", data, alpha=0.5, color="tab:blue")
        violin, points = ax.collections
        self.assertEqual(violin.get_alpha(), 0.15)
        np.testing.assert_allclose(points.get_facecolors(), [to_rgba("tab:blue", 0.5)])
        np.testing.assert_array_equal(points.get_linewidths(), [0])
        # Preserve the old disk's diameter including its 1 pt stroke.
        np.testing.assert_allclose(np.sqrt(points.get_sizes()), [np.sqrt(10) + 1], atol=0.05)

    def test_custom_marker_strokes(self):
        data = pd.DataFrame({"group": "a", "value": [1, 2]})
        for options in ({"edgecolor": "red"}, {"scatter_kws": {"marker": "x"}}):
            with self.subTest(options=options):
                _, ax = plt.subplots()
                sinaplot("group", "value", data, ax=ax, **options)
                self.assertGreater(ax.collections[-1].get_linewidths()[0], 0)

    def test_point_style_and_legacy_arguments(self):
        data = pd.DataFrame({"group": "a", "value": [1, 1, 2, 3, 5]})
        _, old = plt.subplots()
        _, new = plt.subplots()
        # All arguments from the original signature remain positional.
        sinaplot(
            "group",
            "value",
            data,
            True,
            0.8,
            None,
            False,
            old,
            42,
            "even",
            16,
            None,
            "blue",
            None,
            None,
            {"alpha": 0.7, "edgecolor": "red", "linewidth": 0.4},
        )
        sinaplot(
            "group",
            "value",
            data,
            ax=new,
            random_seed=42,
            jitter_method="even",
            color="blue",
            size=4,
            alpha=0.7,
            edgecolor="red",
            linewidth=0.4,
        )
        # A scatter-only alpha leaves the violin unchanged; top-level alpha scales both.
        for ax, violin_alpha in ((old, 0.3), (new, 0.21)):
            violin, points = ax.collections
            self.assertAlmostEqual(violin.get_alpha(), violin_alpha)
            np.testing.assert_array_equal(points.get_sizes(), [16])
            np.testing.assert_allclose(points.get_facecolors(), [to_rgba("blue", 0.7)])
            np.testing.assert_allclose(points.get_edgecolors(), [to_rgba("red", 0.7)])
            np.testing.assert_allclose(points.get_linewidths(), [0.4])
        np.testing.assert_array_equal(
            old.collections[-1].get_offsets(), new.collections[-1].get_offsets()
        )

    def test_scatter_kws_override_point_options(self):
        data = pd.DataFrame({"group": ["a"], "value": [1]})
        ax = sinaplot(
            "group",
            "value",
            data,
            size=4,
            alpha=0.7,
            edgecolor="red",
            linewidth=1,
            scatter_kws={"s": 36, "alpha": 0.5, "edgecolors": "black", "linewidths": 0},
        )
        points = ax.collections[-1]
        np.testing.assert_array_equal(points.get_sizes(), [36])
        self.assertEqual(points.get_alpha(), 0.5)
        np.testing.assert_allclose(points.get_edgecolors(), [to_rgba("black", 0.5)])
        np.testing.assert_array_equal(points.get_linewidths(), [0])

    def test_bw_adjust_multiplies_selected_bandwidth(self):
        data = pd.DataFrame({"group": "a", "value": [1, 1, 2, 3, 5]})
        factor = gaussian_kde(data["value"], bw_method="silverman").factor
        _, first = plt.subplots()
        _, second = plt.subplots()
        sinaplot("group", "value", data, ax=first, bw_method="silverman", bw_adjust=0.5)
        sinaplot("group", "value", data, ax=second, bw_method=factor * 0.5)
        np.testing.assert_allclose(
            first.collections[0].get_paths()[0].vertices,
            second.collections[0].get_paths()[0].vertices,
        )

    def test_hue_colors_do_not_split_density_or_jitter(self):
        data = pd.DataFrame(
            {
                "group": ["a", "b", "a", "b", "a", "b", "c"],
                "value": [1, 2, 2, 3, 1, 4, 5],
                "kind": ["M", "F", "F", "M", None, "M", "unused"],
            },
            index=[1, 1, 3, 5, 7, 7, 8],
        )
        options = dict(order=["b", "a"], random_seed=42, jitter_method="even")
        _, plain = plt.subplots()
        _, colored = plt.subplots()
        sinaplot("value", "group", data.dropna(), ax=plain, **options)
        palette = {"F": "orange", "M": "blue"}
        sinaplot("value", "group", data, ax=colored, hue="kind", palette=palette, **options)
        colored.figure.canvas.draw()
        self.assertEqual(len(colored.collections), 4)
        for i, levels in enumerate(["FMM", "MF"]):
            violin, points = colored.collections[2 * i : 2 * i + 2]
            np.testing.assert_array_equal(
                violin.get_paths()[0].vertices, plain.collections[2 * i].get_paths()[0].vertices
            )
            np.testing.assert_array_equal(
                points.get_offsets(), plain.collections[2 * i + 1].get_offsets()
            )
            expected = [to_rgba(palette[level]) for level in levels]
            np.testing.assert_allclose(points.get_facecolors(), expected)
        legend = colored.get_legend()
        self.assertEqual(legend.get_title().get_text(), "kind")
        self.assertEqual([text.get_text() for text in legend.get_texts()], ["M", "F"])
        markers = legend.findobj(PathCollection)
        self.assertEqual(len(markers), 2)
        for marker, level in zip(markers, ["M", "F"], strict=True):
            np.testing.assert_allclose(marker.get_facecolors(), [to_rgba(palette[level])])
            np.testing.assert_allclose(marker.get_transform().transform((0, 0)), [0, 0])

    def test_named_palette_and_ordered_hue(self):
        data = pd.DataFrame(
            {
                "group": "a",
                "value": [1, 2, 3],
                "kind": pd.Categorical(["b", "a", "b"], categories=["a", "b"], ordered=True),
            }
        )
        ax = sinaplot("group", "value", data, hue="kind", palette="Set1")
        expected = plt.get_cmap("Set1")([1, 0, 1])
        np.testing.assert_allclose(ax.collections[-1].get_facecolors(), expected)
        self.assertEqual([t.get_text() for t in ax.get_legend().get_texts()], ["a", "b"])

    def test_palette_without_hue_colors_each_category(self):
        data = pd.DataFrame({"group": ["a", "a", "b", "b"], "value": [1, 2, 3, 4]})
        ax = sinaplot("group", "value", data, palette=["red", "green"])
        for i, color in enumerate(["red", "green"]):
            violin, points = ax.collections[2 * i : 2 * i + 2]
            np.testing.assert_allclose(violin.get_facecolors(), [to_rgba(color, 0.3)])
            np.testing.assert_allclose(points.get_facecolors(), [to_rgba(color)])
        self.assertIsNone(ax.get_legend())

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

    def test_one_kde_evaluation_covers_unsorted_and_tied_values(self):
        values = np.array([3.0, 1.0, 1.0, -2.0, 0.5, 3.0])
        data = pd.DataFrame({"group": "a", "value": values})
        kde = gaussian_kde(values)
        evaluate = Mock(wraps=kde)
        with patch("sinaplot.gaussian_kde", return_value=evaluate):
            ax = sinaplot("group", "value", data, random_seed=42)

        evaluate.assert_called_once()
        grid = evaluate.call_args.args[0]
        np.testing.assert_array_equal(grid, np.unique(grid))
        widths = 0.4 * kde(values) / kde(grid).max()
        expected = np.random.default_rng(42).uniform(-widths, widths)
        np.testing.assert_allclose(ax.collections[-1].get_offsets()[:, 0], expected)

    def test_even_jitter_is_independent_of_dpi(self):
        data = pd.DataFrame({"group": "a", "value": np.repeat([0, 1, 2, 3], 6)})
        for x, y in (("group", "value"), ("value", "group")):
            for size in (1, 36):
                with self.subTest(x=x, size=size):
                    offsets = []
                    for dpi in (100, 200):
                        _, ax = plt.subplots(figsize=(4, 3), dpi=dpi)
                        sinaplot(
                            x,
                            y,
                            data,
                            ax=ax,
                            jitter_method="even",
                            random_seed=42,
                            point_size=size,
                            violin=False,
                        )
                        offsets.append(ax.collections[0].get_offsets())
                    np.testing.assert_allclose(*offsets)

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

    def test_mean_and_default_t_interval(self):
        data = pd.DataFrame({"group": "a", "value": [1, np.nan, 3, np.inf]})
        ax = sinaplot("group", "value", data, mean=True, violin=False)
        (summary,) = ax.containers
        marker, caps, bars = summary.lines
        np.testing.assert_allclose(marker.get_xydata(), [[0, 2]])
        self.assertEqual(marker.get_marker(), "_")
        self.assertEqual(len(caps), 2)
        for cap in caps:
            self.assertEqual(marker.get_marker(), cap.get_marker())
            self.assertEqual(marker.get_markersize(), cap.get_markersize())
            self.assertEqual(marker.get_markeredgewidth(), cap.get_markeredgewidth())
        # For [1, 3], SE = 1 and t with one degree of freedom is Cauchy.
        radius = np.tan(0.95 * np.pi / 2)
        np.testing.assert_allclose(bars[0].get_segments()[0], [[0, 2 - radius], [0, 2 + radius]])
        low, high = ax.get_ylim()
        self.assertLess(low, 2 - radius)
        self.assertGreater(high, 2 + radius)
        self.assertEqual(ax.collections[0].get_alpha(), 0.5)

    def test_violin_and_point_opacity(self):
        data = pd.DataFrame({"group": "a", "value": [1, 2, 3]})
        for options, expected in (
            ({}, (0.15, 0.5)),
            ({"alpha": 0}, (0, 0)),
            ({"alpha": 1}, (0.3, 1)),
            ({"violin_kws": {"alpha": 0.3}}, (0.3, 0.5)),
            ({"scatter_kws": {"alpha": 0.8}}, (0.15, 0.8)),
        ):
            with self.subTest(options=options):
                _, ax = plt.subplots()
                sinaplot("group", "value", data, ax=ax, mean=True, **options)
                violin, points = ax.collections[:2]
                self.assertEqual((violin.get_alpha(), points.get_alpha()), expected)

    def test_horizontal_mean_with_custom_ci_and_hue(self):
        data = pd.DataFrame({"group": "a", "value": [1, 3, 100], "kind": ["M", "F", None]})
        _, ax = plt.subplots()
        ax.set_xlim(0, 4)
        sinaplot(
            "value",
            "group",
            data,
            ax=ax,
            hue="kind",
            order=["empty", "a"],
            mean=True,
            ci=0.5,
            alpha=0.8,
            jitter_method="even",
        )
        (summary,) = ax.containers
        marker, caps, bars = summary.lines
        np.testing.assert_allclose(marker.get_xydata(), [[2, 1]])
        self.assertEqual(marker.get_marker(), "|")
        self.assertEqual([cap.get_marker() for cap in caps], ["|", "|"])
        np.testing.assert_allclose(bars[0].get_segments()[0], [[1, 1], [3, 1]])
        self.assertEqual(ax.get_xlim(), (0, 4))
        self.assertEqual(ax.collections[1].get_alpha(), 0.8)

    def test_mean_without_interval(self):
        data = pd.DataFrame({"group": ["a", "a", "a", "b"], "value": [0.1, 0.1, 0.1, 2]})
        ax = sinaplot("group", "value", data, mean=True)
        for i, value in enumerate([0.1, 2]):
            marker, _, bars = ax.containers[i].lines
            np.testing.assert_array_equal(marker.get_xydata(), [[i, value]])
            self.assertFalse(bars)

        _, ax = plt.subplots()
        data = pd.DataFrame({"group": "a", "value": [1, 2, 6]})
        sinaplot("group", "value", data, ax=ax, mean=True, ci=None, scatter_kws={"alpha": 1})
        marker, _, bars = ax.containers[0].lines
        np.testing.assert_allclose(marker.get_xydata(), [[0, 3]])
        self.assertEqual(marker.get_marker(), "_")
        self.assertFalse(bars)
        self.assertEqual(ax.collections[1].get_alpha(), 1)

    def test_invalid_inputs(self):
        data = pd.DataFrame({"group": ["a"], "value": [1.0]})
        with self.assertRaisesRegex(ValueError, "max_width"):
            sinaplot("group", "value", data, max_width=0)
        with self.assertRaisesRegex(ValueError, "jitter_method"):
            sinaplot("group", "value", data, jitter_method="center")
        with self.assertRaises(KeyError):
            sinaplot("missing", "value", data)
        with self.assertRaisesRegex(KeyError, "unknown"):
            sinaplot("group", "value", data, hue="unknown")
        for name, value in (
            ("ci", 0),
            ("ci", 1),
            ("ci", 95),
            ("size", -1),
            ("alpha", 1.1),
            ("linewidth", -1),
            ("bw_adjust", 0),
            ("orient", "z"),
            ("palette", []),
            ("palette", {"b": "red"}),
        ):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                sinaplot("group", "value", data, **{name: value})
        with self.assertRaisesRegex(ValueError, "No finite observations"):
            sinaplot("group", "value", pd.DataFrame({"group": ["a"], "value": [np.inf]}))


if __name__ == "__main__":
    unittest.main()
