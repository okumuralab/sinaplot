# sinaplot

[![PyPI](https://img.shields.io/pypi/v/sinaplot)](https://pypi.org/project/sinaplot/)
[![CI](https://github.com/okumuralab/sinaplot/actions/workflows/ci.yml/badge.svg)](https://github.com/okumuralab/sinaplot/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

`sinaplot` draws [SinaPlots](https://doi.org/10.1101/028191) from pandas data
with Matplotlib. A SinaPlot shows every observation while using the width of
the point distribution to represent the estimated density.

This implementation has two features intended to make comparisons more
truthful:

- The area of each violin is proportional to the number of observations in
  that group. A larger group therefore has a larger envelope instead of every
  violin being normalized independently.
- `jitter_method="even"` spreads nearby points in display space, reducing
  overlap and producing a more even visual density.

![Vertical and horizontal SinaPlots of penguin body mass by species](https://raw.githubusercontent.com/okumuralab/sinaplot/main/docs/example.png)

## Installation

```console
pip install sinaplot
```

Python 3.10 or later is required.

## Quick start

The examples use Seaborn only to load the penguins dataset. Install it with
`pip install seaborn` if needed. The first load requires internet access.

```python
import matplotlib.pyplot as plt
import seaborn as sns
from sinaplot import sinaplot

penguins = sns.load_dataset("penguins")
sinaplot(x="species", y="body_mass_g", data=penguins, jitter_method="even")
plt.show()
```

Swap `x` and `y` for a horizontal plot:

```python
plt.figure()
sinaplot(x="body_mass_g", y="species", data=penguins, jitter_method="even")
plt.show()
```

When only `x` is numeric, categories run from top to bottom on the y-axis.
If both columns are numeric, `x` is treated as the category as before.
Use `orient="h"` to put numeric group labels on the y-axis instead.

### Point and violin opacity

By default, observations are filled disks without outlines. Use `alpha` to
adjust both layers, whether or not you show the mean. For example,
`alpha=0.5` gives the points an opacity of 0.5 and the violin an opacity
of 0.15. To change only the points, use `scatter_kws={"alpha": 0.5}`.

In 0.2.0, `alpha` affected only the points. To reproduce the old marker
style, use `point_size=10, linewidth=1` and set the point opacity in
`scatter_kws`.

![Penguins with alpha set to 1 and 0.5](https://raw.githubusercontent.com/okumuralab/sinaplot/main/docs/point-alpha.png)

### Show means and confidence intervals

```python
plt.figure()
sinaplot(x="species", y="body_mass_g", data=penguins, jitter_method="even", mean=True)
plt.show()
```

![Mean body mass and 95% confidence interval for each species](https://raw.githubusercontent.com/okumuralab/sinaplot/main/docs/mean-ci.png)

The middle tick marks the sample mean. The outer ticks show a two-sided 95%
confidence interval based on Student's t distribution with *n* − 1 degrees
of freedom. Use `ci=0.90` for a 90% interval or `ci=None` for the mean
alone. A single observation has no interval. For a constant group the
interval collapses to the mean. With `hue`, the mean and interval use all
plotted observations in the category, just like the violin.

With `mean=True`, `alpha` defaults to 0.5. The mean and interval stay fully
visible. To keep the violin at its original opacity, pass `violin_kws={"alpha": 0.3}`.

### Color points by another variable

Use `hue` to distinguish groups of points within each violin. The following
example colors penguins by sex but estimates a single density per species:

```python
plt.figure()
sinaplot(
    x="species",
    y="body_mass_g",
    data=penguins,
    hue="sex",
    palette="Set1",
    color="0.6",
    size=4,
    alpha=0.8,
    edgecolor="white",
    linewidth=0.3,
    bw_adjust=0.8,
    jitter_method="even",
    random_seed=42,
)
plt.show()
```

![Penguin body mass by species, colored by sex](https://raw.githubusercontent.com/okumuralab/sinaplot/main/docs/hue.png)

Each distinct `hue` value gets a color and a legend entry. Ordered pandas
categoricals keep their order; otherwise colors follow the first appearance
of each level. To fix the colors independently of row order, pass a mapping
such as `palette={"Male": "tab:blue", "Female": "tab:orange"}`.
Without `hue`, a palette colors both points and violins by category.
Palette names refer to Matplotlib colormaps, not Seaborn-specific palettes.

### Matplotlib customization

`sinaplot` returns the Matplotlib `Axes`, so normal Matplotlib customization
continues to work:

```python
plt.figure()
ax = sinaplot(
    "species",
    "body_mass_g",
    penguins,
    order=["Gentoo", "Chinstrap", "Adelie"],
    color="tab:purple",
    violin_kws={"alpha": 0.2},
    scatter_kws={"edgecolor": "white", "linewidth": 0.3},
)
ax.set_title("Penguin body mass by species")
plt.show()
```

## Main options

| Option | Meaning |
| --- | --- |
| `violin=True` | Draw the sample-size-scaled density envelope. |
| `mean=False` | Overlay each category's mean and confidence interval. |
| `ci=0.95` | Set the confidence level (strictly between 0 and 1) or omit the interval with `None`. |
| `max_width=0.8` | Set the maximum full width in category-axis units. |
| `point_size=17` | Set the marker area in points squared. The default disk is about 4.1 points across. |
| `size=None` | Set marker size in points, as in Seaborn's stripplot. `size=4` overrides `point_size` with 16. |
| `alpha=None` | Set point opacity from 0 to 1. Violin opacity is `0.3 * alpha`. |
| `edgecolor=None`, `linewidth=None` | Disks have no outline by default. Set an edge color or line width in points to add one. |
| `orient=None` | Infer the orientation, or group on x (`"v"`, `"x"`) or y (`"h"`, `"y"`). |
| `hue=None` | Color points by a column without splitting the violin or jitter calculation. |
| `palette=None` | Pass a Matplotlib colormap name or object, a sequence of colors, or a level-to-color mapping. |
| `jitter_method="random"` | Randomly place points inside the envelope. |
| `jitter_method="even"` | Iteratively spread nearby points to reduce overlap. |
| `random_seed=None` | Make either placement method reproducible. |
| `order=None` | Set an explicit category order. Ordered pandas categoricals are respected automatically. |
| `bw_method=None` | Pass a KDE bandwidth method to SciPy. |
| `bw_adjust=1` | Multiply the selected bandwidth by a positive factor. For example, `0.5` halves it. |
| `violin_kws`, `scatter_kws` | Pass styling options to Matplotlib. |

Explicit `scatter_kws` override the marker size, opacity and edge options.
With `hue`, use `palette` for point colors and `color` for the violin.

Rows with missing categories, missing hue values (when used), or non-finite
or missing numerical values are omitted. Groups with fewer than two distinct
values cannot have a kernel density estimate and are represented by a line
parallel to the category axis.

## How area scaling works

For each group, the displayed kernel density is numerically normalized over
the plotted range and then multiplied by the number of finite observations in
that group. All groups use one common width scale. Consequently, violin
area is proportional to sample size, while the local width still represents
density.

The density grid includes every observed value, so a single KDE evaluation
per group supplies both the violin outline and the width available to each
point.

With `jitter_method="even"`, nearby points repel each other in display
coordinates. Marker sizes are converted from points to pixels using the
figure DPI. For reproducible placement, set `random_seed` and keep the axes
the same physical size. For a group of *n* observations, the calculation
uses O(*n*) working memory and O(*n*²) time.

## Development

```console
git clone https://github.com/okumuralab/sinaplot.git
cd sinaplot
python -m pip install -e ".[test]"
python -m pytest
```

Build the wheel and source distribution with:

```console
python -m pip install build
python -m build
```

## Reference

Sidiropoulos N, Sohi SH, Pedersen TL, Porse BT, Winther O, Rapin N, Bagger FO.
“SinaPlot: an enhanced chart for simple and truthful representation of single
observations over multiple classes.”
*Journal of Computational and Graphical Statistics* 27(3), 673–676 (2018).
[doi:10.1080/10618600.2017.1366914](https://doi.org/10.1080/10618600.2017.1366914).
Preprint: [doi:10.1101/028191](https://doi.org/10.1101/028191).

This project is an independent Python implementation and is not affiliated
with the authors of the paper or the R packages that implement SinaPlot.

## License

MIT
