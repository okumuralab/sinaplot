"""SinaPlot for pandas and Matplotlib."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from numbers import Real
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import trapezoid
from scipy.stats import gaussian_kde

__all__ = ["sinaplot"]
__version__ = "0.1.0"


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
    point_size: float = 10,
    order: Sequence[Any] | None = None,
    color: Any = None,
    bw_method: str | float | None = None,
    violin_kws: Mapping[str, Any] | None = None,
    scatter_kws: Mapping[str, Any] | None = None,
):
    """Draw a SinaPlot.

    A SinaPlot places every observation at a horizontal offset determined by
    its group's kernel density.  When ``violin=True``, the same density is
    drawn behind the points.  Violin areas are proportional to group sample
    sizes.

    Parameters
    ----------
    x, y
        Names of the categorical and numerical columns in ``data``.
    data
        A pandas DataFrame or another table supporting column access,
        ``dropna``, and boolean row selection.
    violin
        Draw the density envelope behind the observations.
    max_width
        Maximum full width of a group, in x-axis category units.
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
        Default marker area passed to ``Axes.scatter``.
    order
        Explicit category order. By default, ordered pandas categoricals keep
        their declared order; other values keep their order of appearance.
    color
        Matplotlib color shared by points and violins. Defaults to the first
        color in the axes property cycle.
    bw_method
        Bandwidth method passed to :class:`scipy.stats.gaussian_kde`.
    violin_kws, scatter_kws
        Additional keyword arguments passed to ``Axes.fill_betweenx`` and
        ``Axes.scatter``. Values here override the corresponding defaults.

    Returns
    -------
    matplotlib.axes.Axes
        The axes containing the plot.

    Notes
    -----
    Rows with a missing category or a missing/non-finite numerical value are
    omitted. A group with fewer than two distinct values cannot have a KDE;
    it is shown as a horizontal line when ``violin=True``.
    """
    if not isinstance(max_width, Real) or not np.isfinite(max_width):
        raise TypeError("max_width must be a finite number")
    if max_width <= 0:
        raise ValueError("max_width must be positive")
    if jitter_method not in {"even", "random"}:
        raise ValueError("jitter_method must be 'even' or 'random'")
    if not isinstance(point_size, Real) or not np.isfinite(point_size):
        raise TypeError("point_size must be a finite number")
    if point_size < 0:
        raise ValueError("point_size must be non-negative")

    missing_columns = [column for column in (x, y) if column not in data]
    if missing_columns:
        names = ", ".join(repr(column) for column in missing_columns)
        raise KeyError(f"Column(s) not found in data: {names}")

    plot_data = data.dropna(subset=[x, y]).copy()
    try:
        numerical_values = np.asarray(plot_data[y], dtype=float)
    except (TypeError, ValueError) as error:
        raise TypeError(f"Column {y!r} must contain numerical values") from error
    finite = np.isfinite(numerical_values)
    plot_data = plot_data.loc[finite].copy()
    plot_data[y] = numerical_values[finite]
    if len(plot_data) == 0:
        raise ValueError("No finite observations remain after filtering")

    categories = _category_order(plot_data[x], order)
    if not categories:
        raise ValueError("No categories are available to plot")

    if ax is None:
        ax = plt.gca()
    rng = np.random.default_rng(random_seed)
    if color is None:
        color = plt.rcParams["axes.prop_cycle"].by_key()["color"][0]

    values_by_category = {
        category: plot_data.loc[plot_data[x] == category, y].to_numpy(dtype=float)
        for category in categories
    }
    if not any(len(values) for values in values_by_category.values()):
        raise ValueError("The requested order contains no observed categories")

    density_data: dict[Any, tuple[Any, np.ndarray, np.ndarray, float]] = {}
    density_max = 0.0
    for category, values in values_by_category.items():
        kde = _make_kde(values, bw_method)
        if kde is None:
            continue
        grid = np.unique(np.concatenate([np.linspace(values.min(), values.max(), 256), values]))
        grid_density = np.asarray(kde(grid), dtype=float)
        integral = float(trapezoid(grid_density, grid))
        if not np.isfinite(integral) or integral <= 0:
            continue
        grid_density /= integral
        value_density = np.asarray(kde(values), dtype=float) / integral
        weighted_max = len(values) * max(float(grid_density.max()), float(value_density.max()))
        density_max = max(density_max, weighted_max)
        density_data[category] = (kde, grid, grid_density, integral)

    half_width = max_width / 2
    fallback_max_n = max(
        (
            len(values)
            for category, values in values_by_category.items()
            if category not in density_data
        ),
        default=1,
    )

    ax.set_xlim(-0.5, len(categories) - 0.5)
    all_values = np.concatenate([values for values in values_by_category.values() if len(values)])
    if ax.get_autoscaley_on():
        y_min, y_max = float(np.min(all_values)), float(np.max(all_values))
        y_span = y_max - y_min
        y_margin = (
            (0.5 if y_min == 0 else max(abs(y_min) * 0.05, np.finfo(float).eps))
            if y_span == 0
            else y_span * 0.05
        )
        ax.set_ylim(y_min - y_margin, y_max + y_margin)

    violin_options = {"color": color, "alpha": 0.3, "zorder": 1}
    violin_options.update(dict(violin_kws or {}))
    scatter_options = {"color": color, "s": point_size, "zorder": 3}
    scatter_options.update(dict(scatter_kws or {}))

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

        x0_pixel = ax.transData.transform((category_index, values[0]))[0]
        x1_pixel = ax.transData.transform((category_index + 1, values[0]))[0]
        x_pixels_per_data = x1_pixel - x0_pixel
        y_pixels = ax.transData.transform(np.column_stack([np.full(n, category_index), values]))[
            :, 1
        ]
        pixel_softening = max(float(np.sqrt(point_size)) * 0.6, 1.0)

        dy = y_pixels[:, None] - y_pixels[None, :]
        dy_sq = dy * dy + pixel_softening * pixel_softening
        np.fill_diagonal(dy_sq, np.inf)

        def candidate_scores(i: int, candidates: np.ndarray) -> np.ndarray:
            dx = (candidates[:, None] - jitter) * x_pixels_per_data
            distance2 = dx * dx + dy_sq[i]
            repulsion = np.sum(1 / distance2, axis=1)
            relative_x = np.abs(candidates) / widths[i]
            wall_penalty = 0.5 * np.median(repulsion) * relative_x**4
            return repulsion + wall_penalty

        for _ in range(iterations):
            for i in rng.permutation(n):
                if widths[i] <= 0:
                    jitter[i] = 0
                    continue
                candidates = np.linspace(-widths[i], widths[i], candidate_count)
                candidates = np.unique(np.r_[candidates, jitter[i], 0.0])
                for _ in range(2):
                    scores = candidate_scores(i, candidates)
                    best = candidates[np.argmin(scores)]
                    step = candidates[1] - candidates[0] if len(candidates) > 1 else widths[i]
                    lo = max(-widths[i], best - step)
                    hi = min(widths[i], best + step)
                    candidates = np.linspace(lo, hi, 11)
                jitter[i] = candidates[np.argmin(candidate_scores(i, candidates))]
        return jitter

    for index, category in enumerate(categories):
        values = values_by_category[category]
        n = len(values)
        if n == 0:
            continue

        details = density_data.get(category)
        if details is None or density_max == 0:
            widths = np.full(n, half_width * n / fallback_max_n)
            if violin:
                line_options = dict(violin_options)
                line_options.setdefault("linewidth", 2)
                ax.hlines(
                    values[0],
                    index - widths[0],
                    index + widths[0],
                    **line_options,
                )
        else:
            kde, grid, grid_density, integral = details
            scaled_density = n * grid_density / density_max * half_width
            if violin:
                ax.fill_betweenx(
                    grid,
                    index - scaled_density,
                    index + scaled_density,
                    **violin_options,
                )
            widths = n * np.asarray(kde(values), dtype=float) / integral
            widths = np.minimum(widths / density_max * half_width, half_width)

        jitter = (
            random_jitter(widths)
            if jitter_method == "random"
            else even_jitter(values, widths, index)
        )
        ax.scatter(index + jitter, values, **scatter_options)

    ax.set_xticks(range(len(categories)), labels=categories)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    if title is not None:
        ax.set_title(title)
    ax.grid(show_grid)
    return ax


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
