"""Static calibration diagnostics for the three April forecast distributions."""

from pathlib import Path

import numpy as np

from .download import atomic_output
from .scenarios import TARGETS


def calibration_figure(report: dict[str, dict], levels: np.ndarray, path: Path) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    figure = Figure(figsize=(10.8, 9.4), layout="constrained", facecolor="white")
    FigureCanvasAgg(figure)
    figure.suptitle("April 2024 probabilistic forecast calibration", fontsize=17, fontweight="semibold")
    axes = figure.subplots(3, 2)
    names = ("Wind generation", "Day-ahead price", "Imbalance price")
    colors = {"raw": "#246493", "calibrated": "#b45128"}
    for i, (name, label) in enumerate(zip(TARGETS, names, strict=True)):
        reliability, pit = axes[i]
        reliability.plot([0, 1], [0, 1], color="#606a73", linewidth=1, linestyle="--", label="Ideal")
        pit.axhline(0.10, color="#606a73", linewidth=1, linestyle="--")
        for mode, color in colors.items():
            values = report[name][mode]
            legend = "Raw quantiles" if mode == "raw" else "Recalibrated"
            reliability.plot(levels, values["empirical_quantile_frequency"], marker="o", markersize=3.5,
                             color=color, label=legend)
            pit.stairs(np.asarray(values["pit_histogram_10_bins"]) / values["rows"], np.arange(11) / 10,
                       color=color, linewidth=1.8, label=legend)
        reliability.set(title=f"{label} · reliability", ylabel="Observed fraction", xlim=(0, 1), ylim=(0, 1))
        pit.set(title=f"{label} · PIT", ylabel="Share of outcomes", xlim=(0, 1), ylim=(0, None),
                xticks=np.linspace(0, 1, 6))
        for axis in (reliability, pit):
            axis.xaxis.set_major_formatter(PercentFormatter(1))
            axis.yaxis.set_major_formatter(PercentFormatter(1))
            axis.spines[["top", "right"]].set_visible(False)
            axis.grid(axis="y", color="#dbe1e6", linewidth=0.8)
            axis.set_axisbelow(True)
    axes[0, 0].legend(loc="upper left", frameon=False)
    axes[2, 0].set_xlabel("Nominal quantile")
    axes[2, 1].set_xlabel("Probability integral transform")
    with atomic_output(path) as temporary:
        figure.savefig(temporary, format="png", dpi=150, facecolor=figure.get_facecolor())
