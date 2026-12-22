"""Compare vertical and horizontal SinaPlots of penguin body mass."""

import matplotlib.pyplot as plt
import seaborn as sns

from sinaplot import sinaplot


def make_example():
    """Return the example figure and axes."""
    penguins = sns.load_dataset("penguins")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    sinaplot(
        x="species",
        y="body_mass_g",
        data=penguins,
        jitter_method="even",
        random_seed=42,
        ax=axes[0],
    )
    sinaplot(
        x="body_mass_g",
        y="species",
        data=penguins,
        jitter_method="even",
        random_seed=42,
        ax=axes[1],
    )
    fig.tight_layout()
    return fig, axes


if __name__ == "__main__":
    make_example()
    plt.show()
