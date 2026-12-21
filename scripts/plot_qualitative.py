from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/qualitative"
OUTPUT = ROOT / "figures/qualitative"

OUTPUT.mkdir(parents=True, exist_ok=True)

STEPS = [0, 10, 20, 50]

BASELINE = "formal_sigma0.00_seed1_Ja33nl"

MATCHED = [
    (BASELINE,
     "episode_00_failure", "σ = 0.00\nFailure", 101000, 0),

    ("formal_sigma0.05_seed1_uK5uMy",
     "episode_00_success", "σ = 0.05\nSuccess", 101000, 1),

    ("formal_sigma0.10_seed1_6l0oQm",
     "episode_00_failure", "σ = 0.10\nFailure", 101000, 0),

    ("formal_sigma0.20_seed1_2bPs5Q",
     "episode_00_success", "σ = 0.20\nSuccess", 101000, 1),
]

BASELINE_COMPARISON = [
    (BASELINE, "episode_01_success",
     "Success\nSeed 101001", 101001, 1),

    (BASELINE, "episode_00_failure",
     "Failure\nSeed 101000", 101000, 0),
]


def validate_episode(run, episode, scenario, success):
    with (DATA / run / "episode_results.csv").open() as f:
        rows = list(csv.DictReader(f))

    matches = [
        row for row in rows
        if row["video"] == episode + ".mp4"
    ]

    assert len(matches) == 1

    row = matches[0]

    assert int(row["scenario_seed"]) == scenario
    assert int(row["final_success"]) == success


def make_figure(rows, filename):
    fig, axes = plt.subplots(
        len(rows),
        len(STEPS),
        figsize=(10, 1.9 * len(rows)),
        squeeze=False
    )

    for i, (run, episode, label, scenario, success) in enumerate(rows):

        validate_episode(run, episode, scenario, success)

        for j, step in enumerate(STEPS):
            ax = axes[i, j]

            path = (
                DATA / run / episode /
                f"step_{step:02d}.png"
            )

            assert path.is_file(), f"Missing image: {path}"

            ax.imshow(plt.imread(path))
            ax.axis("off")

            if i == 0:
                ax.set_title(f"Step {step}", fontsize=11)

            if j == 0:
                ax.text(
                    -0.07, 0.5, label,
                    transform=ax.transAxes,
                    ha="right",
                    va="center",
                    fontsize=10
                )

    fig.subplots_adjust(
        left=0.18,
        right=0.99,
        top=0.92,
        bottom=0.03,
        wspace=0.04,
        hspace=0.10
    )

    for extension in ("png", "pdf"):
        path = OUTPUT / f"{filename}.{extension}"

        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight",
            facecolor="white"
        )

        print(f"Saved: {path}")

    plt.close(fig)


make_figure(MATCHED, "matched_scenario")
make_figure(BASELINE_COMPARISON, "clean_success_failure")

print("\nQualitative figures generated successfully.")
