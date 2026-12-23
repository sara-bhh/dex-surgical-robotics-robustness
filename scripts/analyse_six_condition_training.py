from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]

RAW = [
    ROOT / "results/raw/formal_robustness",
    ROOT / "results/raw/formal_robustness_additional",
    ROOT / "results/raw/formal_robustness_exploratory"
]
OUT = ROOT / "results/analysis/six_condition_training"
FIG = ROOT / "figures/six_condition_training"

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

SIGMAS = [0.00, 0.05, 0.07, 0.09, 0.10, 0.20]
SEEDS = [1, 2, 3, 4, 5]

COLORS = ["#333333", "#0072B2", "#CC79A7", "#56B4E9", "#E69F00", "#009E73"]
MARKERS = ["o", "s", "P", "X", "^", "D"]

plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
})

# --------------------------------------------------
# 1. Load and validate complete experimental runs
# --------------------------------------------------

records = []
found = set()
excluded = []

for run in sorted(
    run for root in RAW
    for run in root.glob("formal_*")
):

    info = dict(
        line.split(": ", 1)
        for line in (run / "run_info.txt").read_text().splitlines()
        if ": " in line
    )

    if "Finished" not in info:
        excluded.append(run.name)
        continue

    seed = int(info["Seed"])
    sigma = float(info["Guidance noise"])

    assert (seed, sigma) not in found

    df = pd.read_csv(run / "eval.csv")

    assert len(df) == 10
    assert df["step"].tolist() == list(
        range(5000, 50001, 5000)
    )

    df["seed"] = seed
    df["sigma"] = sigma
    df["run_id"] = run.name

    records.append(df)
    found.add((seed, sigma))

expected = {
    (seed, sigma)
    for seed in SEEDS
    for sigma in SIGMAS
}

assert found == expected

data = pd.concat(records, ignore_index=True)
data = data.sort_values(["sigma", "seed", "step"])

assert len(data) == 300

data.to_csv(OUT / "combined_evaluations.csv", index=False)

# --------------------------------------------------
# 2. Calculate individual experimental metrics
# --------------------------------------------------

rows = []

for (sigma, seed), group in data.groupby(["sigma", "seed"]):

    group = group.sort_values("step")

    steps = group["step"].to_numpy()
    success = group["episode_sr"].to_numpy()

    # Normalised trapezoidal area over observed points.
    auc = np.trapz(success, steps) / (steps[-1] - steps[0])

    # Exploratory late-training fluctuation metric.
    late = group.loc[
        group["step"] >= 30000, "episode_sr"
    ].to_numpy()

    fluctuation = np.abs(np.diff(late)).mean()

    rows.append({
        "sigma": sigma,
        "seed": seed,
        "final_success": success[-1],
        "final_return": group["episode_reward"].iloc[-1],
        "peak_success": success.max(),
        "normalised_auc": auc,
        "late_fluctuation": fluctuation,
    })

per_seed = pd.DataFrame(rows)

per_seed.to_csv(
    OUT / "per_seed_metrics.csv", index=False
)

# --------------------------------------------------
# 3. Aggregate metrics across training seeds
# --------------------------------------------------

summary = per_seed.groupby("sigma").agg(
    n_seeds=("seed", "count"),
    final_success_mean=("final_success", "mean"),
    final_success_sd=("final_success", "std"),
    final_return_mean=("final_return", "mean"),
    final_return_sd=("final_return", "std"),
    auc_mean=("normalised_auc", "mean"),
    auc_sd=("normalised_auc", "std"),
    fluctuation_mean=("late_fluctuation", "mean"),
    fluctuation_sd=("late_fluctuation", "std"),
).reset_index()

summary.to_csv(
    OUT / "condition_summary.csv", index=False
)

curves = data.groupby(["sigma", "step"]).agg(
    success_mean=("episode_sr", "mean"),
    success_sd=("episode_sr", "std"),
    reward_mean=("episode_reward", "mean"),
    reward_sd=("episode_reward", "std"),
).reset_index()

curves.to_csv(
    OUT / "learning_curve_summary.csv", index=False
)

# --------------------------------------------------
# 4. Matched-seed comparisons against clean DEX
# --------------------------------------------------

clean = per_seed[per_seed["sigma"] == 0.00]

comparison = per_seed.merge(
    clean[["seed", "final_success", "normalised_auc"]],
    on="seed",
    suffixes=("", "_clean")
)

comparison["success_change_pp"] = 100 * (
    comparison["final_success"]
    - comparison["final_success_clean"]
)

comparison["auc_change"] = (
    comparison["normalised_auc"]
    - comparison["normalised_auc_clean"]
)

comparison.to_csv(
    OUT / "paired_comparisons.csv", index=False
)

# --------------------------------------------------
# 5. Learning curves: success and return
# --------------------------------------------------

def save_figure(fig, name):
    fig.savefig(
        FIG / f"{name}.png",
        bbox_inches="tight"
    )
    fig.savefig(
        FIG / f"{name}.pdf",
        bbox_inches="tight"
    )
    plt.close(fig)


fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

for sigma, color, marker in zip(SIGMAS, COLORS, MARKERS):

    sub = curves[curves["sigma"] == sigma]

    x = sub["step"].to_numpy()

    mean = sub["success_mean"].to_numpy() * 100
    sd = sub["success_sd"].to_numpy() * 100

    axes[0].plot(
        x, mean,
        color=color,
        marker=marker,
        markersize=4,
        label=f"sigma = {sigma:.2f}"
    )

    axes[0].fill_between(
        x,
        np.maximum(0, mean - sd),
        np.minimum(100, mean + sd),
        color=color,
        alpha=0.12
    )

    mean = sub["reward_mean"].to_numpy()
    sd = sub["reward_sd"].to_numpy()

    axes[1].plot(
        x, mean,
        color=color,
        marker=marker,
        markersize=4
    )

    axes[1].fill_between(
        x, mean - sd, mean + sd,
        color=color,
        alpha=0.12
    )

axes[0].set_title("(a) Evaluation success")
axes[0].set_ylabel("Success rate (%)")
axes[0].set_ylim(0, 105)

axes[1].set_title("(b) Evaluation return")
axes[1].set_ylabel("Mean episode return")

for ax in axes:
    ax.set_xlabel("Environment training steps")
    ax.grid(alpha=0.2)
    ax.ticklabel_format(style="plain", axis="x")

axes[0].legend(frameon=False, loc="upper left")

fig.tight_layout()

save_figure(fig, "learning_curves")

# --------------------------------------------------
# 6. Final performance and sample efficiency
# --------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

metrics = [
    ("final_success", "Final success rate (%)", 100),
    ("normalised_auc", "Normalised success AUC", 1),
]

for ax, (metric, ylabel, scale) in zip(axes, metrics):

    # Matched observations from each seed.
    for seed in SEEDS:
        sub = per_seed[per_seed["seed"] == seed]
        sub = sub.sort_values("sigma")

        ax.plot(
            SIGMAS,
            sub[metric] * scale,
            marker="o",
            linewidth=1,
            alpha=0.55,
            label=f"Seed {seed}"
        )

    means = per_seed.groupby("sigma")[metric].mean()
    sds = per_seed.groupby("sigma")[metric].std()

    ax.errorbar(
        SIGMAS,
        means * scale,
        yerr=sds * scale,
        fmt="D",
        color="black",
        capsize=5,
        markersize=6,
        label="Mean +/- SD",
        zorder=5
    )

    ax.set_xticks(SIGMAS)
    ax.set_xticklabels([f"{s:.2f}" for s in SIGMAS], rotation=45)
    ax.set_xlabel(r"Guidance noise standard deviation ($\sigma$)")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.2)

axes[0].set_ylim(0, 105)
axes[1].set_ylim(0, 1.05)

axes[0].set_title("(a) Training-time final evaluation")
axes[1].set_title("(b) Sample efficiency")
axes[1].legend(frameon=False, fontsize=9)

fig.tight_layout()

save_figure(fig, "final_performance_and_auc")

# --------------------------------------------------
# 7. Late-training fluctuations
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(6, 4))

means = per_seed.groupby("sigma")["late_fluctuation"].mean()
sds = per_seed.groupby("sigma")["late_fluctuation"].std()

ax.bar(
    range(len(SIGMAS)),
    means * 100,
    yerr=sds * 100,
    capsize=5,
    color=COLORS,
    alpha=0.8
)

for i, sigma in enumerate(SIGMAS):
    sub = per_seed[per_seed["sigma"] == sigma]
    ax.scatter(
        i + np.linspace(-0.12, 0.12, len(sub)),
        sub["late_fluctuation"] * 100,
        color="black",
        s=18,
        zorder=5
    )

ax.set_xticks(range(len(SIGMAS)))
ax.set_xticklabels([f"{s:.2f}" for s in SIGMAS], rotation=45)
ax.set_xlabel("Guidance noise standard deviation")
ax.set_ylabel("Mean absolute success change (pp)")
ax.set_title("Late-training fluctuations: 30k-50k steps")
ax.grid(axis="y", alpha=0.2)

fig.tight_layout()

save_figure(fig, "late_training_fluctuations")

# --------------------------------------------------
# 8. Print verification results
# --------------------------------------------------

print("\n===== ANALYSIS VALIDATION =====")
print("Completed runs:", len(found))
print("Evaluation records:", len(data))
print("Excluded interrupted attempts:", excluded)

print("\n===== INDIVIDUAL SEED METRICS =====")
print(per_seed.round(4).to_string(index=False))

print("\n===== CONDITION SUMMARY =====")
print(summary.round(4).to_string(index=False))

print("\n===== PAIRED COMPARISONS =====")
print(comparison[
    ["sigma", "seed", "success_change_pp", "auc_change"]
].round(4).to_string(index=False))

print("\nAnalysis files:", OUT)
print("Figures:", FIG)

print("\nANALYSIS COMPLETED SUCCESSFULLY")
