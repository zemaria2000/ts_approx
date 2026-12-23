"""
Plot ESS execution time and discretised domain coverage (Figure 9) with top
panel headers (a) and (b), preserving the original grid and legend formatting.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt

from decode_ts.plotting import Plots
from decode_ts.utils import load_configs


def main():
    configs = load_configs()
    plots = Plots()

    results_csv = os.path.join(configs.folders.results, "processing_times", "results.csv")
    results = pd.read_csv(results_csv)

    markers = ["o", "s", "v", "^", "D", "X", "p", "h", "*", "P", "<", ">", "d"]

    fig, ax = plt.subplots(ncols=2, figsize=(18, 4))

    for i, (encoded_dim, group) in enumerate(results.groupby("dim")):
        ax[0].plot(
            group["ds_size"],
            group["process_time_mean"],
            marker=markers[i],
            linestyle="-",
            markersize=5,
            label=f"dim = {encoded_dim}",
            color=plots.palettes.custom_palette[i],
        )

        ax[1].plot(
            group["ds_size"],
            group["coverage_mean"],
            marker=markers[i],
            linestyle="-",
            markersize=5,
            label=f"dim = {encoded_dim}",
            color=plots.palettes.custom_palette[i],
        )

    # Panel (a) - Execution times
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].set_xlabel("No. of ESS samples - log scale")
    ax[0].set_ylabel("Execution time (s) - log scale")
    ax[0].set_title(r"\textbf{(a)} ESS execution time", pad=10, fontsize=15)
    ax[0].grid(True, which="major", linestyle="--", alpha=0.5)

    # Panel (b) - Dataset coverage
    ax[1].set_xscale("log")
    ax[1].set_yscale("log")
    ax[1].set_xlabel("No. of ESS samples - log scale")
    ax[1].set_ylabel("Dataset coverage - log scale")
    ax[1].set_title(r"\textbf{(b)} Discretised domain coverage", pad=10, fontsize=15)
    ax[1].grid(True, which="major", linestyle="--", alpha=0.5)

    # Shared legend below both subplots
    handles, labels = ax[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=len(labels),
        frameon=True,
        fontsize=12,
    )

    out_dir = os.path.join(configs.folders.figures, "processing_times_ess")
    os.makedirs(out_dir, exist_ok=True)

    output_pdf = os.path.join(out_dir, "execution_times_and_coverage.pdf")
    output_png = os.path.join(out_dir, "execution_times_and_coverage.png")
    fig.savefig(output_pdf, bbox_inches="tight")
    fig.savefig(output_png, bbox_inches="tight", dpi=300)
    plt.close(fig)

    print(f"Saved figure to:\n  - {output_pdf}\n  - {output_png}")


if __name__ == "__main__":
    main()
