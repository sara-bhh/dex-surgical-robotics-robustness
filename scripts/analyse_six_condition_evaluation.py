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
    ROOT / "results/raw/extended_evaluation_additional",
    ROOT / "results/raw/extended_evaluation_exploratory"
]
OUT = ROOT / "results/analysis/six_condition_evaluation"
FIG = ROOT / "figures/six_condition_evaluation"

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

runs = sorted(
    run for root in RAW
    for run in root.glob("formal_*")
)

assert len(runs) == 30

episodes = pd.concat([
    pd.read_csv(run / "episode_results.csv")
    for run in runs
], ignore_index=True)

steps = pd.concat([
    pd.read_csv(run / "step_results.csv")
    for run in runs
], ignore_index=True)

assert len(episodes) == 3000
assert len(steps) == 153000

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

assert len(check) == 3000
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

expected_pairs = {
    (sigma, seed)
    for sigma in (0.00, 0.05, 0.07, 0.09, 0.10, 0.20)
    for seed in (1, 2, 3, 4, 5)
}

assert set(zip(
    per_seed["sigma"],
    per_seed["training_seed"]
)) == expected_pairs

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

    archive_roots = [
        ROOT / "results/raw/formal_robustness",
        ROOT / "results/raw/formal_robustness_additional",
        ROOT / "results/raw/formal_robustness_exploratory"
    ]

    matches = [
        archive / run.name
        for archive in archive_roots
        if (archive / run.name / "eval.csv").is_file()
    ]

    assert len(matches) == 1, run.name

    training_run = matches[0]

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

assert len(initial) == 30

original = initial.pivot(
    index="sigma",
    columns="training_seed",
    values="initial_success_rate"
).sort_index().to_numpy()

assert original.shape == (6, 5)
assert np.isfinite(original).all()

initial.to_csv(
    OUT / "initial_evaluation_per_seed.csv",
    index=False
)

sigmas = [0.00, 0.05, 0.07, 0.09, 0.10, 0.20]
labels = [f"{s:.2f}" for s in sigmas]

colors = ["#333333", "#0072B2", "#CC79A7", "#56B4E9", "#E69F00", "#009E73"]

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

x = np.arange(len(sigmas))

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

bottom = np.zeros(len(sigmas))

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


# ==================================================
# EXPLORATORY NOISE SENSITIVITY ANALYSIS
# ==================================================

paired_summary = paired.groupby("sigma").agg(
    n_seeds=("training_seed", "count"),
    success_change_mean_pp=("success_change_pp", "mean"),
    success_change_sd_pp=("success_change_pp", "std"),
    return_change_mean=("return_change", "mean"),
    return_change_sd=("return_change", "std")
).reset_index()

assert (paired_summary["n_seeds"] == 5).all()

# Student t critical value for a two-sided
# 95% interval with four degrees of freedom.

t_critical = 2.776445

paired_summary["ci95_halfwidth_pp"] = (
    t_critical *
    paired_summary["success_change_sd_pp"] /
    np.sqrt(paired_summary["n_seeds"])
)

paired_summary["ci95_lower_pp"] = (
    paired_summary["success_change_mean_pp"] -
    paired_summary["ci95_halfwidth_pp"]
)

paired_summary["ci95_upper_pp"] = (
    paired_summary["success_change_mean_pp"] +
    paired_summary["ci95_halfwidth_pp"]
)

paired_summary["within_descriptive_tolerance"] = (
    paired_summary["success_change_mean_pp"] >= -5
)

paired_summary["study_phase"] = np.where(
    paired_summary["sigma"].isin([0.07, 0.09]),
    "Exploratory",
    "Primary"
)

paired_summary.to_csv(
    OUT / "paired_condition_summary.csv",
    index=False
)

# Figure 4: final performance versus noise.

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

baseline = float(
    summary.loc[
        summary["sigma"] == 0,
        "success_rate_mean"
    ].iloc[0]
)

for ax, metric, ylabel in [
    (axes[0], "success_rate", "Final success rate (%)"),
    (axes[1], "mean_return", "Mean episode return")
]:

    for seed in (1, 2, 3, 4, 5):

        sub = per_seed[
            per_seed["training_seed"] == seed
        ].sort_values("sigma")

        ax.plot(
            sub["sigma"],
            sub[metric],
            marker="o",
            linewidth=1,
            alpha=0.5,
            label=f"Seed {seed}"
        )

    ax.errorbar(
        summary["sigma"],
        summary[f"{metric}_mean"],
        yerr=summary[f"{metric}_std"],
        fmt="D",
        color="black",
        capsize=4,
        markersize=6,
        label="Mean +/- SD",
        zorder=10
    )

    ax.set_xticks(sigmas)
    ax.set_xticklabels(labels, rotation=45)
    ax.set_xlabel(
        r"Guidance noise standard deviation ($\sigma$)"
    )
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.2)

axes[0].axhline(
    baseline,
    color="grey",
    linestyle="--",
    label="Clean baseline mean"
)

axes[0].axhline(
    baseline - 5,
    color="#D55E00",
    linestyle=":",
    linewidth=2,
    label="Exploratory tolerance"
)

axes[0].set_ylim(0, 105)
axes[0].set_title("(a) Final task success")
axes[1].set_title("(b) Final episode return")

axes[0].legend(frameon=False, fontsize=8)

save_figure(fig, "noise_sensitivity")

# Figure 5: paired differences against baseline.

fig, ax = plt.subplots(figsize=(8, 5))

for seed in (1, 2, 3, 4, 5):

    sub = paired[
        (paired["training_seed"] == seed) &
        (paired["sigma"] != 0)
    ].sort_values("sigma")

    ax.plot(
        sub["sigma"],
        sub["success_change_pp"],
        color="grey",
        alpha=0.4,
        marker="o",
        linewidth=1
    )

sub = paired_summary[
    paired_summary["sigma"] != 0
]

for _, row in sub.iterrows():

    color = (
        "#CC79A7"
        if row["study_phase"] == "Exploratory"
        else "#0072B2"
    )

    ax.errorbar(
        row["sigma"],
        row["success_change_mean_pp"],
        yerr=row["ci95_halfwidth_pp"],
        fmt="D",
        color=color,
        capsize=5,
        markersize=7,
        zorder=10
    )

ax.axhline(
    0,
    color="black",
    linestyle="--",
    label="No change"
)

ax.axhline(
    -5,
    color="#D55E00",
    linestyle=":",
    linewidth=2,
    label="Exploratory tolerance"
)

ax.plot(
    [], [], "D",
    color="#0072B2",
    label="Primary condition"
)

ax.plot(
    [], [], "D",
    color="#CC79A7",
    label="Exploratory condition"
)

ax.plot(
    [], [], color="grey",
    alpha=0.4,
    marker="o",
    label="Individual paired seed"
)

ax.set_xticks(sigmas[1:])
ax.set_xticklabels(labels[1:], rotation=45)

ax.set_xlabel(
    r"Guidance noise standard deviation ($\sigma$)"
)

ax.set_ylabel(
    "Success change from clean DEX (pp)"
)

ax.set_title(
    "Paired mean differences and approximate 95% CIs"
)

ax.grid(axis="y", alpha=0.2)
ax.legend(frameon=False, fontsize=9)

save_figure(fig, "paired_noise_sensitivity")

print("\n===== SIX-CONDITION PAIRED SUMMARY =====")

print(
    paired_summary.round(3).to_string(index=False)
)

print("\nClean baseline:", baseline)
print("Descriptive tolerance:", baseline - 5)
print("\nNoise sensitivity analysis completed.")
