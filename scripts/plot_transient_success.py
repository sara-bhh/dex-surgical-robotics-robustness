from pathlib import Path
import json

import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

ROOT = Path(__file__).resolve().parents[1]

RUN = (
    ROOT / "results/qualitative/transient_success"
    / "formal_sigma0.20_seed3_Ep2SGE"
)

OUT = ROOT / "figures/qualitative"
OUT.mkdir(parents=True, exist_ok=True)

metadata = json.loads(
    (RUN / "recording_metadata.json").read_text()
)

data = pd.read_csv(
    RUN / "step_results.csv"
).sort_values("step")

assert len(data) == 51
assert metadata["matched_original_trajectory"]

first_success = metadata["first_success_step"]
first_loss = metadata["first_loss_of_success_step"]

fig = plt.figure(figsize=(12, 6.5))

grid = fig.add_gridspec(
    2, 4,
    height_ratios=[1, 1.1]
)

snapshots = [
    (0, "Initial state"),
    (first_success, "First success"),
    (first_loss, "Success lost"),
    (50, "Final failure")
]

for i, (step, label) in enumerate(snapshots):

    ax = fig.add_subplot(grid[0, i])

    image = mpimg.imread(
        RUN / "snapshots" / f"step_{step:02d}.png"
    )

    ax.imshow(image)
    ax.set_title(f"Step {step}: {label}", fontsize=11)
    ax.axis("off")

# Goal-distance trajectory.

ax = fig.add_subplot(grid[1, :2])

ax.plot(
    data["step"],
    data["goal_distance"],
    color="#0072B2",
    linewidth=2
)

ax.axvline(
    first_success,
    color="#009E73",
    linestyle="--",
    label="First success"
)

ax.axvline(
    first_loss,
    color="#D55E00",
    linestyle="--",
    label="Success lost"
)

ax.set_xlabel("Simulation step")
ax.set_ylabel("Goal distance (simulator units)")
ax.set_title("(a) Goal-distance trajectory")
ax.legend(frameon=False)
ax.grid(alpha=0.2)

# Actual task success at each step.

ax = fig.add_subplot(grid[1, 2:])

valid = data.dropna(subset=["success"])

ax.step(
    valid["step"],
    valid["success"],
    where="post",
    color="#333333",
    linewidth=2
)

ax.axvline(
    first_success,
    color="#009E73",
    linestyle="--"
)

ax.axvline(
    first_loss,
    color="#D55E00",
    linestyle="--"
)

ax.set_xlabel("Simulation step")
ax.set_ylabel("Task outcome")
ax.set_yticks([0, 1])
ax.set_yticklabels(["Unsuccessful", "Successful"])
ax.set_ylim(-0.15, 1.15)
ax.set_xlim(0, 50)
ax.set_title("(b) Task success over time")
ax.grid(alpha=0.2)

fig.tight_layout()

for ext in ("png", "pdf"):
    fig.savefig(
        OUT / f"transient_success_sequence.{ext}",
        dpi=300,
        bbox_inches="tight"
    )

plt.close(fig)

print("Transient-success figure created.")
print("First success:", first_success)
print("First loss of success:", first_loss)
print("Successful steps:", int(valid["success"].sum()))
print("Output directory:", OUT)
