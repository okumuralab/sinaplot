"""Create a reproducible SinaPlot without downloading a dataset."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sinaplot import sinaplot


def make_example():
    """Return the example figure and axes."""
    rng = np.random.default_rng(7)
    data = pd.DataFrame(
        {
            "condition": np.repeat(["Control", "Treatment A", "Treatment B"], [50, 90, 130]),
            "response": np.concatenate(
                [
                    rng.normal(0.0, 0.8, 50),
                    rng.normal(0.7, 1.0, 90),
                    np.r_[rng.normal(-0.2, 0.45, 65), rng.normal(1.7, 0.55, 65)],
                ]
            ),
        }
    )

    fig, ax = plt.subplots(figsize=(7, 4.5))
    sinaplot(
        x="condition",
        y="response",
        data=data,
        jitter_method="even",
        random_seed=42,
        point_size=14,
        ax=ax,
    )
    fig.tight_layout()
    return fig, ax


if __name__ == "__main__":
    figure, _ = make_example()
    plt.show()
