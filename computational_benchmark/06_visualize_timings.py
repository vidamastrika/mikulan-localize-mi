"""Export publication figures and the run-level or summary values used in them."""
import os
import statistics

from common import METHODS, RAW, SCENARIOS, STAGES, TOTAL, parser, read_csv, write_csv
from summary import group_rows, repeated_units

LABELS = ("Within-subject", "LOSO no-warp", "LOSO fsaverage", "LOSO Average-Seven")
COLORS = dict(zip(SCENARIOS, ("#0072B2", "#D55E00", "#009E73", "#CC79A7")))
STAGE_LABELS = ("Input preparation", "Inverse reconstruction", "Distance evaluation")


def boxplot(ax, series, positions, color, width):
    for values, position in zip(series, positions):
        if values:
            ax.boxplot(values, positions=[position], widths=width, patch_artist=True, manage_ticks=False,
                       boxprops=dict(facecolor=color, edgecolor=color, alpha=.56),
                       medianprops=dict(color="#17202a", linewidth=1.2),
                       whiskerprops=dict(color=color), capprops=dict(color=color),
                       flierprops=dict(marker=".", markersize=2, markeredgecolor=color, alpha=.55))


def save(fig, directory, stem):
    for extension in ("pdf", "png"):
        fig.savefig(directory / f"{stem}.{extension}", dpi=600, bbox_inches="tight")


def positive_log(ax, values):
    if values and min(values) > 0:
        ax.set_yscale("log")


def main():
    args = parser(__doc__).parse_args()
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/mikulan-computational-benchmark-mpl")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    directory = args.output / "figures"
    raw = read_csv(args.output / RAW)
    units = repeated_units(raw)
    directory.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    legend = [Patch(color=COLORS[s], label=label) for s, label in zip(SCENARIOS, LABELS)]
    groups = group_rows(units, ("scenario", "method"))
    fields = ("scenario", "subject", "run", "method")
    for field, stem, label in (
        (STAGES[1], "01_inverse_runtime", "Inverse reconstruction (s)"),
        (TOTAL, "02_total_runtime", "Total computational time (s)"),
    ):
        fig, ax = plt.subplots(figsize=(12, 4.5), layout="constrained")
        for offset, scenario in enumerate(SCENARIOS):
            series = [[r[field] for r in groups.get((scenario, m), []) if r[field] != ""] for m in METHODS]
            positions = [i + (offset - 1.5) * .19 for i in range(len(METHODS))]
            boxplot(ax, series, positions, COLORS[scenario], .16)
        ax.set_xticks(range(len(METHODS)), METHODS, rotation=32, ha="right")
        ax.set(ylabel=label)
        positive_log(ax, [row[field] for row in units if row[field] != ""])
        ax.grid(axis="y", alpha=.2)
        ax.legend(handles=legend, ncols=4, frameon=False, loc="upper center", bbox_to_anchor=(.5, 1.14))
        write_csv(directory / f"{stem}.csv", (*fields, field), units)
        save(fig, directory, stem)
        plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(11, 4.1), layout="constrained")
    for ax, field, heading in zip(axes, STAGES, STAGE_LABELS):
        for position, scenario in enumerate(SCENARIOS):
            boxplot(ax, [[r[field] for r in units if r["scenario"] == scenario and r[field] != ""]],
                    [position], COLORS[scenario], .55)
        ax.set_xticks(range(4), ("Within", "No-warp", "fsaverage", "Avg-Seven"), rotation=35, ha="right")
        ax.set(title=heading, ylabel="Wall time (s)")
        positive_log(ax, [row[field] for row in units if row[field] != ""])
        ax.grid(axis="y", alpha=.2)
    write_csv(directory / "03_stage_runtime.csv", (*fields, *STAGES), units)
    save(fig, directory, "03_stage_runtime")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    scatter = []
    markers = ("o", "s", "D", "^", "v", ">", "<", "P", "X", "h", "*", "8")
    for (scenario, method), group in groups.items():
        paired = [r for r in group if r[STAGES[1]] != "" and r["localization_distance_mm"] != ""]
        if not paired:
            continue
        seconds = statistics.median(r[STAGES[1]] for r in paired)
        distance = statistics.median(r["localization_distance_mm"] for r in paired)
        scatter.append(dict(scenario=scenario, method=method, median_inverse_seconds=seconds,
                            median_distance_mm=distance, n_runs=len(paired)))
        ax.scatter(seconds, distance, color=COLORS[scenario], marker=markers[METHODS.index(method)], s=44)
    if scatter and all(r["median_inverse_seconds"] > 0 for r in scatter):
        ax.set_xscale("log")
    ax.set(xlabel="Median inverse reconstruction (s)", ylabel="Median archived-policy distance (mm)")
    ax.grid(alpha=.18)
    ax.legend(handles=legend, ncols=2, frameon=False)
    method_handles = [Line2D([], [], linestyle="none", color="#333333", marker=marker, label=method)
                      for method, marker in zip(METHODS, markers)]
    fig.legend(handles=method_handles, loc="outside right center", frameon=False)
    write_csv(directory / "04_distance_runtime.csv",
              ("scenario", "method", "median_inverse_seconds", "median_distance_mm", "n_runs"), scatter)
    save(fig, directory, "04_distance_runtime")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    participants = sorted({r["subject"] for r in raw})
    participant_groups = group_rows(units, ("scenario", "subject"))
    for offset, scenario in enumerate(SCENARIOS):
        series = [[r[TOTAL] for r in participant_groups.get((scenario, subject), []) if r[TOTAL] != ""]
                  for subject in participants]
        positions = [i + (offset - 1.5) * .19 for i in range(len(participants))]
        boxplot(ax, series, positions, COLORS[scenario], .16)
    ax.set_xticks(range(len(participants)), participants)
    ax.set(ylabel="Run-method total computational time (s)", xlabel="Participant")
    positive_log(ax, [row[TOTAL] for row in units if row[TOTAL] != ""])
    ax.grid(axis="y", alpha=.2)
    ax.legend(handles=legend, ncols=4, frameon=False, loc="upper center", bbox_to_anchor=(.5, 1.14))
    write_csv(directory / "05_participant_runtime.csv", (*fields, TOTAL), units)
    save(fig, directory, "05_participant_runtime")
    plt.close(fig)


if __name__ == "__main__":
    main()
