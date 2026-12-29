"""SinaPlot for pandas and Matplotlib."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from numbers import Real
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cbook import normalize_kwargs
from matplotlib.collections import PathCollection
from matplotlib.colors import Colormap, ListedColormap, to_rgba
from scipy.integrate import trapezoid
from scipy.stats import gaussian_kde, t

__all__ = ["sinaplot"]
__version__ = "0.3.0"


def sinaplot(
    x: str,
    y: str,
    data: Any,
    violin: bool = True,
    max_width: float = 0.8,
    title: str | None = None,
    show_grid: bool = False,
    ax: Any = None,
    random_seed: int | None = None,
    jitter_method: str = "random",
    point_size: float = 17,
    order: Sequence[Any] | None = None,
    color: Any = None,
    bw_method: str | float | None = None,
    violin_kws: Mapping[str, Any] | None = None,
    scatter_kws: Mapping[str, Any] | None = None,
    *,
    size: float | None = None,
    alpha: float | None = None,
    edgecolor: Any = None,
    linewidth: float | None = None,
    orient: str | None = None,
    bw_adjust: float = 1,
    hue: str | None = None,
    palette: str | Colormap | Sequence[Any] | Mapping[Any, Any] | None = None,
    mean: bool = False,
    ci: float | None = 0.95,
):
    """Draw a SinaPlot.

    A SinaPlot places every observation at a category-axis offset determined by
    its group's kernel density.  When ``violin=True``, the same density is
    drawn behind the points.  Violin areas are proportional to group sample
    sizes.

    Parameters
    ----------
    x, y
        Column names in ``data``. If only ``x`` is numeric, the plot is
        horizontal. Otherwise ``y`` supplies the numerical values, unless
        overridden by ``orient``.
    data
        A pandas DataFrame or another table supporting column access,
        ``dropna``, and boolean row selection.
    violin
        Draw the density envelope behind the observations.
    max_width
        Maximum full width of a group, in category-axis units.
    title
        Optional axes title.
    show_grid
        Show the Matplotlib axes grid.
    ax
        Matplotlib Axes to draw into. The current axes is used by default.
    random_seed
        Seed for reproducible point placement.
    jitter_method
        ``"random"`` samples offsets uniformly inside the density envelope.
        ``"even"`` iteratively spreads nearby observations in display space.
    point_size
        Marker area in points squared, passed to ``Axes.scatter``. The
        default draws a filled disk about 4.1 points across.
    order
        Explicit category order. By default, ordered pandas categoricals keep
        their declared order; other values keep their order of appearance.
    color
        Matplotlib color shared by points and violins. Defaults to the first
        color in the axes property cycle.
    bw_method
        Bandwidth method passed to :class:`scipy.stats.gaussian_kde`.
    violin_kws, scatter_kws
        Additional keyword arguments passed to ``Axes.fill_betweenx``
        (``Axes.fill_between`` for horizontal plots) and ``Axes.scatter``.
        Values here override the corresponding defaults.
    size
        Marker size in points. Overrides ``point_size`` with ``size ** 2``.
    alpha
        Point opacity. The violin uses 0.3 times this value whether or not
        the mean is shown. With ``mean=True``, the default is 0.5. Settings in
        ``scatter_kws`` and ``violin_kws`` override their respective defaults.
    edgecolor, linewidth
        Point edge color and edge width in points. By default the disks
        have no outline.
    orient
        ``"v"`` or ``"x"`` groups on x; ``"h"`` or ``"y"`` groups on y.
        The default is to infer the orientation from the column types.
    bw_adjust
        Positive multiplier for the bandwidth selected by ``bw_method``.
    hue
        Column whose levels determine point colors and legend entries.
        Rows missing this column's value are omitted. Density and jitter
        are computed jointly across levels within each category.
    palette
        Matplotlib colormap name or object, sequence of colors, or mapping
        from levels to colors. Without ``hue``, color both points and
        violins by category. With ``hue``, only the points are recolored.
    mean
        Mark the sample mean of each category with a short line parallel
        to the interval caps, pooling all hue levels.
    ci
        Confidence level between 0 and 1 for the two-sided Student's t
        interval when ``mean=True``. Use ``None`` for just the mean. A single
        observation is always shown without an interval.

    Returns
    -------
    matplotlib.axes.Axes
        The axes containing the plot.

    Notes
    -----
    Rows with a missing category or a missing/non-finite numerical value are
    omitted. A group with fewer than two distinct values cannot have a KDE;
    it is shown as a line parallel to the category axis when ``violin=True``.
    """
    for name, value in (("max_width", max_width), ("bw_adjust", bw_adjust)):
        _check_finite(name, value)
        if value <= 0:
            raise ValueError(f"{name} must be positive")
    if jitter_method not in {"even", "random"}:
        raise ValueError("jitter_method must be 'even' or 'random'")
    for name, value in (("point_size", point_size), ("size", size), ("linewidth", linewidth)):
        if value is None and name != "point_size":
            continue
        _check_finite(name, value)
        if value < 0:
            raise ValueError(f"{name} must be non-negative")
    if alpha is not None:
        _check_finite("alpha", alpha)
        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be between 0 and 1")
    if orient not in (None, "v", "h", "x", "y"):
        raise ValueError("orient must be 'v', 'h', 'x', 'y', or None")
    if ci is not None:
        _check_finite("ci", ci)
        if not 0 < ci < 1:
            raise ValueError("ci must be strictly between 0 and 1")

    columns = [x, y]
    if hue is not None and hue not in columns:
        columns.append(hue)
    missing_columns = [column for column in columns if column not in data]
    if missing_columns:
        names = ", ".join(repr(column) for column in missing_columns)
        raise KeyError(f"Column(s) not found in data: {names}")

    plot_data = data.dropna(subset=columns).copy()
    if orient is None:
        horizontal = plot_data[x].dtype.kind in "iuf" and plot_data[y].dtype.kind not in "iuf"
    else:
        horizontal = orient in ("h", "y")
    category_col, value_col = (y, x) if horizontal else (x, y)
    try:
        numerical_values = np.asarray(plot_data[value_col], dtype=float)
    except (TypeError, ValueError) as error:
        raise TypeError(f"Column {value_col!r} must contain numerical values") from error
    finite = np.isfinite(numerical_values)
    plot_data = plot_data.loc[finite].copy()
    plot_data[value_col] = numerical_values[finite]
    if len(plot_data) == 0:
        raise ValueError("No finite observations remain after filtering")

    categories = _category_order(plot_data[category_col], order)
    if not categories:
        raise ValueError("No categories are available to plot")

    if ax is None:
        ax = plt.gca()
    rng = np.random.default_rng(random_seed)
    if color is None:
        color = plt.rcParams["axes.prop_cycle"].by_key()["color"][0]

    values_by_category = {}
    hues_by_category = {}
    for category in categories:
        mask = plot_data[category_col] == category
        values_by_category[category] = plot_data.loc[mask, value_col].to_numpy(dtype=float)
        if hue is not None:
            hues_by_category[category] = list(plot_data.loc[mask, hue])
    if not any(len(values) for values in values_by_category.values()):
        raise ValueError("The requested order contains no observed categories")

    category_colors = {}
    if hue is not None:
        observed = plot_data.loc[plot_data[category_col].isin(categories), hue]
        hue_colors = _palette_colors(_category_order(observed, None), palette)
    elif palette is not None:
        category_colors = _palette_colors(categories, palette)

    density_data: dict[Any, tuple[np.ndarray, np.ndarray]] = {}
    density_max = 0.0
    for category, values in values_by_category.items():
        kde = _make_kde(values, bw_method)
        if kde is None:
            continue
        if bw_adjust != 1:
            kde.set_bandwidth(kde.factor * bw_adjust)
        grid = np.unique(np.concatenate([np.linspace(values.min(), values.max(), 256), values]))
        grid_density = np.asarray(kde(grid), dtype=float)
        integral = float(trapezoid(grid_density, grid))
        if not np.isfinite(integral) or integral <= 0:
            continue
        grid_density /= integral
        density_max = max(density_max, len(values) * float(grid_density.max()))
        density_data[category] = (grid, grid_density)

    half_width = max_width / 2
    fallback_max_n = max(
        (
            len(values)
            for category, values in values_by_category.items()
            if category not in density_data
        ),
        default=1,
    )

    if horizontal:
        ax.set_ylim(len(categories) - 0.5, -0.5)
        set_ticks, set_limits = ax.set_yticks, ax.set_xlim
        autoscale = ax.get_autoscalex_on()
        fill, lines = ax.fill_between, ax.vlines
    else:
        ax.set_xlim(-0.5, len(categories) - 0.5)
        set_ticks, set_limits = ax.set_xticks, ax.set_ylim
        autoscale = ax.get_autoscaley_on()
        fill, lines = ax.fill_betweenx, ax.hlines

    summaries = {}
    if mean:
        for category, values in values_by_category.items():
            if len(values):
                summaries[category] = _mean_interval(values, ci)

    if autoscale:
        all_values = np.concatenate(list(values_by_category.values()))
        low, high = float(np.min(all_values)), float(np.max(all_values))
        for center, radius in summaries.values():
            if radius is not None:
                low, high = min(low, center - radius), max(high, center + radius)
        margin = (
            (0.5 if low == 0 else max(abs(low) * 0.05, np.finfo(float).eps))
            if high == low
            else (high - low) * 0.05
        )
        set_limits(low - margin, high + margin)

    if mean and alpha is None:
        alpha = 0.5
    violin_options = {"alpha": 0.3, "zorder": 1}
    scatter_options = {"s": point_size if size is None else float(size) ** 2, "zorder": 3}
    if alpha is not None:
        scatter_options["alpha"] = alpha
        violin_options["alpha"] *= alpha
    violin_options.update(dict(violin_kws or {}))
    if edgecolor is not None:
        scatter_options["edgecolor"] = edgecolor
    if linewidth is not None:
        scatter_options["linewidth"] = linewidth
    scatter_options.update(normalize_kwargs(dict(scatter_kws or {}), PathCollection))
    # Leave custom markers (including line-only markers such as "x") to Matplotlib.
    if "edgecolor" not in scatter_options and "marker" not in scatter_options:
        scatter_options.setdefault("linewidth", 0)
    if hue is not None and {"color", "c", "facecolor"}.intersection(scatter_options):
        raise ValueError("With hue, use palette instead of point colors in scatter_kws")

    def coordinates(positions: np.ndarray | int, values: np.ndarray | float):
        return (values, positions) if horizontal else (positions, values)

    def random_jitter(widths: np.ndarray) -> np.ndarray:
        return rng.uniform(-widths, widths)

    def even_jitter(
        values: np.ndarray,
        widths: np.ndarray,
        category_index: int,
        iterations: int = 8,
        candidate_count: int = 31,
    ) -> np.ndarray:
        """Spread points by minimizing inverse-square-distance energy."""
        n = len(values)
        jitter = random_jitter(widths)
        if n < 2:
            return jitter

        pixels_per_category = (ax.bbox.height if horizontal else ax.bbox.width) / len(categories)
        xy = np.column_stack(coordinates(np.full(n, category_index), values))
        value_pixels = ax.transData.transform(xy)[:, 0 if horizontal else 1]
        # Scatter areas are in points squared; display distances are in pixels.
        areas = scatter_options["s"]
        if areas is None:
            areas = plt.rcParams["lines.markersize"] ** 2
        softening_pt = np.maximum(0.6 * np.sqrt(np.ravel(areas)), 1.0)
        softening_px2 = (softening_pt * (ax.figure.dpi / 72)) ** 2

        def candidate_scores(i: int, candidates: np.ndarray, value_dist2: np.ndarray) -> np.ndarray:
            offsets = (candidates[:, None] - jitter) * pixels_per_category
            distance2 = offsets * offsets + value_dist2
            repulsion = np.sum(1 / distance2, axis=1)
            relative_offset = np.abs(candidates) / widths[i]
            wall_penalty = 0.5 * np.median(repulsion) * relative_offset**4
            return repulsion + wall_penalty

        for _ in range(iterations):
            for i in rng.permutation(n):
                if widths[i] <= 0:
                    jitter[i] = 0
                    continue
                # Only this row of distances is needed for all refinements of point i.
                delta = value_pixels[i] - value_pixels
                value_dist2 = delta * delta + softening_px2
                value_dist2[i] = np.inf
                candidates = np.linspace(-widths[i], widths[i], candidate_count)
                candidates = np.unique(np.r_[candidates, jitter[i], 0.0])
                for _ in range(2):
                    scores = candidate_scores(i, candidates, value_dist2)
                    best = candidates[np.argmin(scores)]
                    step = candidates[1] - candidates[0] if len(candidates) > 1 else widths[i]
                    lo = max(-widths[i], best - step)
                    hi = min(widths[i], best + step)
                    candidates = np.linspace(lo, hi, 11)
                scores = candidate_scores(i, candidates, value_dist2)
                jitter[i] = candidates[np.argmin(scores)]
        return jitter

    legend_handles = {}
    for index, category in enumerate(categories):
        values = values_by_category[category]
        n = len(values)
        if n == 0:
            continue

        group_color = category_colors.get(category, color)
        envelope = {"color": group_color, **violin_options}
        details = density_data.get(category)
        if details is None or density_max == 0:
            widths = np.full(n, half_width * n / fallback_max_n)
            if violin:
                envelope.setdefault("linewidth", 2)
                lines(
                    values[0],
                    index - widths[0],
                    index + widths[0],
                    **envelope,
                )
        else:
            grid, grid_density = details
            scaled_density = n * grid_density / density_max * half_width
            if violin:
                fill(
                    grid,
                    index - scaled_density,
                    index + scaled_density,
                    **envelope,
                )
            # The sorted grid includes every observation, including tied values.
            widths = scaled_density[np.searchsorted(grid, values)]

        jitter = (
            random_jitter(widths)
            if jitter_method == "random"
            else even_jitter(values, widths, index)
        )
        point_colors = group_color
        if hue is not None:
            levels = hues_by_category[category]
            point_colors = [hue_colors[level] for level in levels]
        options = {"color": point_colors, **scatter_options}
        points = ax.scatter(*coordinates(index + jitter, values), **options)
        if mean:
            center, radius = summaries[category]
            capsize = 4  # Matplotlib uses half the cap length in points.
            ax.errorbar(
                *coordinates(index, center),
                xerr=radius if horizontal else None,
                yerr=None if horizontal else radius,
                fmt="|" if horizontal else "_",
                color="black",
                markersize=2 * capsize,
                markeredgewidth=1.25,
                elinewidth=1,
                capsize=capsize,
                zorder=4,
            )
        if hue is not None:
            for i, level in enumerate(levels):
                if level not in legend_handles:
                    legend_handles[level] = _legend_marker(points, i, level)

    if hue is not None:
        handles, _ = ax.get_legend_handles_labels()
        handles.extend(legend_handles[level] for level in hue_colors)
        ax.legend(handles=handles, title=hue)
    set_ticks(range(len(categories)), labels=categories)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    if title is not None:
        ax.set_title(title)
    ax.grid(show_grid)
    return ax


def _mean_interval(values: np.ndarray, ci: float | None) -> tuple[float, float | None]:
    """Return the mean and the half-width of its two-sided t interval."""
    n = len(values)
    if n == 1 or np.ptp(values) == 0:
        return float(values[0]), None
    center = float(np.mean(values))
    if ci is None:
        return center, None
    critical = t.isf((1 - ci) / 2, df=n - 1)
    return center, float(critical * np.std(values, ddof=1) / np.sqrt(n))


def _check_finite(name: str, value: Any) -> None:
    if not isinstance(value, Real) or not np.isfinite(value):
        raise TypeError(f"{name} must be a finite number")


def _legend_marker(points: PathCollection, index: int, level: Any) -> PathCollection:
    """Copy the style of one point without adding any points to the axes."""

    def sample(values):
        return [values[index % len(values)]] if len(values) else []

    return PathCollection(
        points.get_paths(),
        transform=points.get_transform(),
        sizes=sample(points.get_sizes()),
        facecolors=sample(points.get_facecolors()),
        edgecolors=sample(points.get_edgecolors()),
        linewidths=sample(points.get_linewidths()),
        label=str(level),
    )


def _palette_colors(levels: list[Any], palette: Any) -> dict[Any, Any]:
    """Assign one stable color to each level across all groups."""
    if isinstance(palette, Mapping):
        missing = [level for level in levels if level not in palette]
        if missing:
            raise ValueError(f"palette is missing colors for {missing!r}")
        return {level: to_rgba(palette[level]) for level in levels}
    if palette is None:
        palette = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    if isinstance(palette, str):
        palette = plt.get_cmap(palette)
    if isinstance(palette, Colormap):
        # Use discrete colors in order (e.g. Set1); sample gradients away from the ends.
        if isinstance(palette, ListedColormap) and palette.N < 256:
            palette = palette.colors
        else:
            palette = palette(np.linspace(0, 1, len(levels) + 2)[1:-1])
    colors = [to_rgba(c) for c in palette]
    if not colors:
        raise ValueError("palette must contain at least one color")
    return {level: colors[i % len(colors)] for i, level in enumerate(levels)}


def _category_order(values: Any, order: Sequence[Any] | None) -> list[Any]:
    """Return a validated category order without requiring pandas at import."""
    if order is not None:
        categories = list(order)
        if len(categories) != len(set(categories)):
            raise ValueError("order must not contain duplicate categories")
        return categories

    categorical = getattr(values, "cat", None)
    if categorical is not None and getattr(categorical, "ordered", False):
        observed = set(values)
        return [category for category in categorical.categories if category in observed]
    return list(dict.fromkeys(values))


def _make_kde(values: np.ndarray, bw_method: str | float | None):
    """Return a one-dimensional KDE, or None when density is undefined."""
    if len(values) < 2 or np.ptp(values) == 0:
        return None
    try:
        return gaussian_kde(values, bw_method=bw_method)
    except np.linalg.LinAlgError:
        return None
