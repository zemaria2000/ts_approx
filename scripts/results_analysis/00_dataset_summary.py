"""
Generate a compact summary table and 3-panel overview figure for the 46 UCR
benchmark datasets used in the DECODE-TS experimental evaluation.
"""

import os
import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from decode_ts.plotting import Plots
from decode_ts.utils import load_configs


def load_selected_datasets(configs):
    """Load UCR metadata filtered to the 46 selected benchmark datasets."""
    yaml_path = os.path.join(configs.folders.data, "final_datasets.yaml")
    with open(yaml_path, "r") as f:
        final_ds = {ds.strip().lower() for ds in yaml.safe_load(f)}

    summary_path = os.path.join(configs.folders.datasets, "DataSummary.xlsx")
    df = pd.read_excel(summary_path)

    df["name_lower"] = df["Name"].astype(str).str.strip().str.lower()
    df = df[df["name_lower"].isin(final_ds)].copy()

    df["Samples"] = df["Train "].astype(int) + df["Test "].astype(int)
    df["Classes"] = df["Class"].astype(int)
    df["Length"] = df["Length"].astype(int)
    df["Type"] = df["Type"].astype(str).str.strip()
    df["CompressionRatio"] = df["Length"] / 5.0  # fixed latent dim d_z = 5

    return df.sort_values("Name").reset_index(drop=True)


def plot_dataset_overview(df, plots, output_pdf, output_png=None):
    """Create a 3-panel publication figure summarising the 46 UCR datasets."""
    class_order = [2, 3, 4, 5]
    class_colors = {
        2: plots.palettes.blue_palette[6],
        3: plots.palettes.red_palette[5],
        4: plots.palettes.green_palette[5],
        5: plots.palettes.grey_palette[5],
    }
    class_markers = {2: "o", 3: "s", 4: "^", 5: "D"}

    with plt.rc_context({
        "font.size": 12,
        "axes.titlesize": 13,
        "axes.labelsize": 12,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 10.5,
        "hatch.linewidth": 0.75,
    }):
        fig, axes = plt.subplots(
            1, 3,
            figsize=(15.5, 4.7),
            gridspec_kw={"width_ratios": [1.35, 1.15, 0.95]},
            layout="constrained",
        )

        # ------------------------------------------------------------------
        # (a) Sample size vs. sequence length (coloured by class count)
        # ------------------------------------------------------------------
        ax_a = axes[0]
        med_samples = df["Samples"].median()
        med_length = df["Length"].median()

        ax_a.axvline(
            med_samples, color="grey", linestyle="--", linewidth=1.0,
            alpha=0.75, zorder=1,
        )
        ax_a.axhline(
            med_length, color="grey", linestyle="--", linewidth=1.0,
            alpha=0.75, zorder=1,
        )

        for n_cls in class_order:
            sub = df[df["Classes"] == n_cls]
            ax_a.scatter(
                sub["Samples"],
                sub["Length"],
                s=58,
                color=class_colors[n_cls],
                marker=class_markers[n_cls],
                edgecolors="black",
                linewidths=0.65,
                alpha=0.85,
                label=f"{n_cls} classes",
                zorder=3,
            )

        ax_a.set_xscale("log")
        ax_a.set_xlim(80, 12000)
        ax_a.set_ylim(0, 545)
        ax_a.set_yticks([0, 100, 200, 300, 400, 500])
        ax_a.set_xlabel("Total samples ($M$, log scale)")
        ax_a.set_ylabel("Time-series length ($T$)")
        ax_a.set_title(r"\textbf{(a)} Sample size vs. sequence length", pad=9)
        ax_a.set_axisbelow(True)
        ax_a.grid(True, which="major", linestyle="--", linewidth=0.7, alpha=0.35)

        # Subtle median annotations
        ax_a.text(
            med_samples * 0.90, 515,
            f"Med. = {med_samples:.1f}",
            fontsize=9.5, color="#444444", va="top", ha="right",
        )
        ax_a.text(
            10800, med_length + 12,
            f"Med. = {int(round(med_length))}",
            fontsize=9.5, color="#444444", va="bottom", ha="right",
        )

        ax_a.legend(
            loc="upper center",
            bbox_to_anchor=(0.56, 0.97),
            frameon=True,
            facecolor="white",
            edgecolor="#CCCCCC",
            framealpha=0.95,
            handletextpad=0.4,
            borderpad=0.45,
        )

        # ------------------------------------------------------------------
        # (b) Application domain distribution (neutral bar colour)
        # ------------------------------------------------------------------
        ax_b = axes[1]
        domain_counts = (
            df["Type"]
            .value_counts()
            .rename_axis("Type")
            .reset_index(name="Count")
            .sort_values(["Count", "Type"], ascending=[True, False])
            .set_index("Type")["Count"]
        )
        y_pos = np.arange(len(domain_counts))

        bars_b = ax_b.barh(
            y_pos,
            domain_counts.values,
            height=0.62,
            facecolor="white",
            edgecolor="black",
            hatch="//",
            linewidth=0.85,
            zorder=3,
        )

        total_n = len(df)
        for bar, cnt in zip(bars_b, domain_counts.values):
            pct = 100.0 * cnt / total_n
            ax_b.text(
                cnt + 0.35,
                bar.get_y() + bar.get_height() / 2.0,
                f"{cnt} ({pct:.1f}\\%)",
                va="center",
                ha="left",
                fontsize=9.8,
            )

        ax_b.set_yticks(y_pos)
        ax_b.set_yticklabels(domain_counts.index.tolist())
        ax_b.set_xlim(0, 18.8)
        ax_b.set_xticks([0, 4, 8, 12, 16])
        ax_b.set_xlabel("Number of datasets")
        ax_b.set_title(r"\textbf{(b)} Application domain distribution", pad=9)
        ax_b.set_axisbelow(True)
        ax_b.grid(axis="x", linestyle="--", linewidth=0.7, alpha=0.35)

        # ------------------------------------------------------------------
        # (c) Class-count distribution (same colour mapping as panel a)
        # ------------------------------------------------------------------
        ax_c = axes[2]
        cls_counts = [int((df["Classes"] == c).sum()) for c in class_order]
        x_pos = np.arange(len(class_order))

        bars_c = ax_c.bar(
            x_pos,
            cls_counts,
            width=0.55,
            color=[class_colors[c] for c in class_order],
            edgecolor="black",
            linewidth=0.85,
            alpha=0.9,
            zorder=3,
        )

        for bar, cnt in zip(bars_c, cls_counts):
            pct = 100.0 * cnt / total_n
            ax_c.text(
                bar.get_x() + bar.get_width() / 2.0,
                cnt + 0.7,
                f"{cnt}\n({pct:.1f}\\%)",
                va="bottom",
                ha="center",
                fontsize=9.8,
                linespacing=1.1,
            )

        ax_c.set_xticks(x_pos)
        ax_c.set_xticklabels([str(c) for c in class_order])
        ax_c.set_ylim(0, 38.5)
        ax_c.set_yticks([0, 10, 20, 30])
        ax_c.set_xlabel("Number of classes")
        ax_c.set_ylabel("Number of datasets")
        ax_c.set_title(r"\textbf{(c)} Class-count distribution", pad=9)
        ax_c.set_axisbelow(True)
        ax_c.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.35)

        fig.savefig(output_pdf, bbox_inches="tight")
        if output_png:
            fig.savefig(output_png, dpi=300, bbox_inches="tight")
        plt.close(fig)


def main():
    configs = load_configs()
    plots = Plots()

    df = load_selected_datasets(configs)
    print(f"Loaded {len(df)} selected UCR datasets.")

    out_dir = os.path.join(configs.folders.figures, "00_dataset_summary")
    os.makedirs(out_dir, exist_ok=True)

    output_pdf = os.path.join(out_dir, "dataset_summary_overview.pdf")
    output_png = os.path.join(out_dir, "dataset_summary_overview.png")
    plot_dataset_overview(df, plots, output_pdf, output_png)
    print(f"Saved figure to:\n  - {output_pdf}\n  - {output_png}")


if __name__ == "__main__":
    main()
