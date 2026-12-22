from pathlib import Path
import json

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

RAW = [
    ROOT / "results/raw/extended_evaluation",
    ROOT / "results/raw/extended_evaluation_additional"
]
OUT = ROOT / "results/analysis/final_evaluation"
FIG = ROOT / "figures/final_evaluation"

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

runs = sorted(
    run for root in RAW
    for run in root.glob("formal_*")
)

assert len(runs) == 20

episodes = pd.concat([
    pd.read_csv(run / "episode_results.csv")
    for run in runs
], ignore_index=True)

steps = pd.concat([
    pd.read_csv(run / "step_results.csv")
    for run in runs
], ignore_index=True)

assert len(episodes) == 2000
assert len(steps) == 102000

keys = ["sigma", "training_seed", "scenario_seed"]

assert not episodes.duplicated(keys).any()
assert not steps.duplicated(keys + ["step"]).any()

# Cross-check final success and cumulative rewards.

final_steps = steps[steps["step"] == 50]

check = episodes.merge(
    final_steps[keys + ["success"]],
    on=keys,
    validate="one_to_one"
)

assert len(check) == 2000
assert (check["final_success"] == check["success"]).all()

reward_sum = steps.groupby(keys)["reward"].sum()

expected_return = episodes.set_index(keys)["episode_return"]

np.testing.assert_allclose(
    reward_sum.sort_index(),
    expected_return.sort_index()
)

# Mutually exclusive episode outcomes.

episodes["never_success"] = 1 - episodes["ever_success"]

assert (
    episodes["final_success"] +
    episodes["transient_success"] +
    episodes["never_success"] == 1
).all()

# Aggregate episodes separately for each trained policy.

per_seed = episodes.groupby(
    ["sigma", "training_seed"]
).agg(
    success_rate=("final_success", "mean"),
    mean_return=("episode_return", "mean"),
    mean_final_distance=("final_goal_distance", "mean"),
    mean_episode_distance=("mean_goal_distance", "mean"),
    ever_success_rate=("ever_success", "mean"),
    transient_success_rate=("transient_success", "mean"),
    never_success_rate=("never_success", "mean"),
    mean_first_success_step=("first_success_step", "mean"),
    episodes=("scenario_seed", "count")
).reset_index()

assert (per_seed["episodes"] == 100).all()

for col in (
    "success_rate",
    "ever_success_rate",
    "transient_success_rate",
    "never_success_rate"
):
    per_seed[col] *= 100

metrics = [
    "success_rate",
    "mean_return",
    "mean_final_distance",
    "mean_episode_distance",
    "ever_success_rate",
    "transient_success_rate",
    "never_success_rate",
    "mean_first_success_step"
]

summary = per_seed.groupby("sigma")[metrics].agg(
    ["mean", "std"]
)

summary.columns = [
    f"{metric}_{stat}"
    for metric, stat in summary.columns
]

summary = summary.reset_index()

# Average trajectories within each training seed.

steps["success"] *= 100

trajectory_seed = steps.groupby(
    ["sigma", "training_seed", "step"]
).agg(
    goal_distance=("goal_distance", "mean"),
    success_rate=("success", "mean")
).reset_index()

# Aggregate the five independent trained policies.

trajectory = trajectory_seed.groupby(
    ["sigma", "step"]
)[["goal_distance", "success_rate"]].agg(
    ["mean", "std"]
)

trajectory.columns = [
    f"{metric}_{stat}"
    for metric, stat in trajectory.columns
]

trajectory = trajectory.reset_index()

# Paired differences against the clean DEX baseline.

paired = per_seed.merge(
    per_seed[per_seed["sigma"] == 0][
        ["training_seed", "success_rate", "mean_return"]
    ],
    on="training_seed",
    suffixes=("", "_baseline"),
    validate="many_to_one"
)

paired["success_change_pp"] = (
    paired["success_rate"] -
    paired["success_rate_baseline"]
)

paired["return_change"] = (
    paired["mean_return"] -
    paired["mean_return_baseline"]
)

per_seed.to_csv(OUT / "per_seed_metrics.csv", index=False)
summary.to_csv(OUT / "condition_summary.csv", index=False)
trajectory_seed.to_csv(OUT / "per_seed_trajectories.csv", index=False)
trajectory.to_csv(OUT / "trajectory_summary.csv", index=False)
paired.to_csv(OUT / "paired_comparisons.csv", index=False)

# Original formal evaluation results.

initial_results = []

for run in runs:

    meta = json.loads(
        (run / "metadata.json").read_text()
    )

    checkpoint = ROOT / meta["checkpoint"]

    training_run = checkpoint.parent.parent

    evaluation = pd.read_csv(
        training_run / "eval.csv"
    )

    final = evaluation.iloc[-1]

    assert int(final["step"]) == 50000

    initial_results.append({
        "sigma": float(meta["guidance_noise_std"]),
        "training_seed": int(meta["training_seed"]),
        "initial_success_rate": float(
            final["episode_sr"]
        ) * 100
    })

initial = pd.DataFrame(initial_results)

assert len(initial) == 20

original = initial.pivot(
    index="sigma",
    columns="training_seed",
    values="initial_success_rate"
).sort_index().to_numpy()

assert original.shape == (4, 5)
assert np.isfinite(original).all()

initial.to_csv(
    OUT / "initial_evaluation_per_seed.csv",
    index=False
)

sigmas = [0.00, 0.05, 0.10, 0.20]
labels = [f"{s:.2f}" for s in sigmas]

colors = ["#555555", "#0072B2", "#E69F00", "#009E73"]

plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False
})


def save_figure(fig, name):
    fig.tight_layout()

    for ext in ("png", "pdf"):
        fig.savefig(
            FIG / f"{name}.{ext}",
            dpi=300,
            bbox_inches="tight"
        )

    plt.close(fig)


# Figure 1: original versus extended success.

fig, ax = plt.subplots(figsize=(7, 4.5))

x = np.arange(4)

ax.bar(
    x - 0.18,
    original.mean(axis=1),
    width=0.36,
    yerr=original.std(axis=1, ddof=1),
    capsize=4,
    color="#999999",
    label="Initial: 20 episodes/model"
)

ax.bar(
    x + 0.18,
    summary["success_rate_mean"],
    width=0.36,
    yerr=summary["success_rate_std"],
    capsize=4,
    color="#0072B2",
    label="Extended: 100 episodes/model"
)

ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_xlabel("Guidance noise standard deviation")
ax.set_ylabel("Final success rate (%)")
ax.set_ylim(0, 105)
ax.legend(
    frameon=False,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.18)
)
ax.grid(axis="y", alpha=0.2)

save_figure(fig, "original_vs_extended")

# Figure 2: mean within-episode behaviour.

fig, axes = plt.subplots(1, 2, figsize=(10, 4))

for sigma, color in zip(sigmas, colors):

    data = trajectory[trajectory["sigma"] == sigma]

    for ax, metric in zip(
        axes, ["goal_distance", "success_rate"]
    ):

        t = data["step"].to_numpy()
        mean = data[f"{metric}_mean"].to_numpy()
        sd = data[f"{metric}_std"].to_numpy()

        ax.plot(
            t, mean,
            color=color,
            linewidth=2,
            label=f"sigma = {sigma:.2f}"
        )

        lower = np.maximum(mean - sd, 0)
        upper = mean + sd

        if metric == "success_rate":
            upper = np.minimum(upper, 100)

        ax.fill_between(
            t, lower, upper,
            color=color,
            alpha=0.12
        )

        ax.set_xlabel("Simulation step")
        ax.grid(alpha=0.2)

axes[0].set_title("(a) Goal distance")
axes[0].set_ylabel("Mean goal distance (simulator units)")

axes[1].set_title("(b) Success probability")
axes[1].set_ylabel("Success rate (%)")
axes[1].set_ylim(0, 100)

axes[0].legend(frameon=False)

save_figure(fig, "within_episode_behaviour")

# Figure 3: episode outcomes.

fig, ax = plt.subplots(figsize=(7, 4.5))

bottom = np.zeros(4)

for col, color, label in [
    ("success_rate_mean", "#009E73", "Final success"),
    ("transient_success_rate_mean", "#E69F00",
     "Transient success"),
    ("never_success_rate_mean", "#999999",
     "Never achieved success")
]:
    values = summary[col].to_numpy()

    ax.bar(
        labels,
        values,
        bottom=bottom,
        color=color,
        label=label
    )

    bottom += values

ax.set_xlabel("Guidance noise standard deviation")
ax.set_ylabel("Evaluation episodes (%)")
ax.set_ylim(0, 100)
ax.legend(frameon=False, loc="upper center",
          bbox_to_anchor=(0.5, -0.18))

save_figure(fig, "episode_outcomes")

print("\n===== PER-SEED METRICS =====")
print(per_seed.round(4).to_string(index=False))

print("\n===== CONDITION SUMMARY =====")
print(summary.round(4).to_string(index=False))

print("\n===== PAIRED SUCCESS COMPARISONS =====")
print(paired[[
    "sigma",
    "training_seed",
    "success_rate",
    "success_change_pp",
    "return_change"
]].round(4).to_string(index=False))

print("\nAll extended evaluation analyses completed.")
print(f"Tables: {OUT}")
print(f"Figures: {FIG}")
