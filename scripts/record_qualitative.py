import argparse
import csv
import hashlib
import json
import random
import sys
from pathlib import Path

import gym
import imageio.v2 as imageio
import numpy as np
import torch

from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import surrol.gym

from dex.agents.factory import make_agent
from dex.modules.replay_buffer import get_buffer_sampler
from dex.utils.general_utils import set_seed_everywhere
from dex.utils.rl_utils import get_env_params


parser = argparse.ArgumentParser()
parser.add_argument("run_dir", type=Path)
parser.add_argument("--episodes", type=int, default=20)
args = parser.parse_args()

run = args.run_dir.resolve()

checkpoint = run / "model/weights_ep1000.pth"

assert checkpoint.is_file(), "Checkpoint not found"

# Use the configuration saved during actual training.
cfg = OmegaConf.load(run / ".hydra/config.yaml")

assert cfg.task == "NeedlePick-v0"

cfg.device = "cpu"

seed = int(cfg.seed)
sigma = float(cfg.agent.guidance_noise_std)

output = ROOT / "results/qualitative" / run.name

# Prevent accidental overwriting of previous recordings.
output.mkdir(parents=True, exist_ok=False)

set_seed_everywhere(seed)

env = gym.make(cfg.task)

try:
    env.seed(seed)
    env.action_space.seed(seed)

    env_params = get_env_params(env, cfg)

    buffer_sampler = get_buffer_sampler(
        env, cfg.agent.sampler
    )

    agent = make_agent(
        env_params, buffer_sampler, cfg.agent
    )

    # Load our own locally generated checkpoint.
    saved = torch.load(
        checkpoint,
        map_location="cpu",
        weights_only=False
    )

    agent.load_state_dict(saved["state_dict"])

    # Restore the trained normalisation statistics.
    agent.o_norm = saved["o_norm"]
    agent.g_norm = saved["g_norm"]

    assert int(saved["global_step"]) == 50000

    metadata = {
        "task": str(cfg.task),
        "training_seed": seed,
        "guidance_noise_std": sigma,
        "checkpoint": str(checkpoint.relative_to(ROOT)),
        "checkpoint_sha256": hashlib.sha256(
            checkpoint.read_bytes()
        ).hexdigest(),
        "training_steps": int(saved["global_step"]),
        "checkpoint_score": float(saved["score"]),
        "evaluation_episodes": args.episodes,
        "video_fps": 10,
        "exploration_noise": False,
        "selection_rule": (
            "First episode, first successful episode, "
            "first unsuccessful episode"
        )
    }

    (output / "metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )

    rows = []
    saved_success = False
    saved_failure = False

    def capture_frame():
        frame = np.asarray(env.render("rgb_array"))

        assert frame.ndim == 3
        assert frame.shape[2] == 3

        return frame.astype(np.uint8, copy=True)

    for i in range(args.episodes):

        scenario_seed = 100000 + 1000 * seed + i

        np.random.seed(scenario_seed)
        random.seed(scenario_seed)

        env.seed(scenario_seed)
        env.action_space.seed(scenario_seed)

        obs = env.reset()

        frames = [capture_frame()]

        episode_return = 0.0
        success_history = []

        for step in range(env_params["max_timesteps"]):

            with torch.no_grad():
                action = agent.get_action(obs, noise=False)

            obs, reward, done, info = env.step(action)

            episode_return += float(reward)
            success_history.append(bool(info["is_success"]))

            frames.append(capture_frame())

            if done:
                break

        # Match the original DEX success definition:
        # success at the final environment step.
        final_success = int(success_history[-1])

        reasons = []

        if i == 0:
            reasons.append("matched_scenario")

        if final_success and not saved_success:
            reasons.append("first_success")
            saved_success = True

        if not final_success and not saved_failure:
            reasons.append("first_failure")
            saved_failure = True

        video_name = ""

        if reasons:

            outcome = "success" if final_success else "failure"

            stem = f"episode_{i:02d}_{outcome}"

            video_name = stem + ".mp4"

            imageio.mimwrite(
                output / video_name,
                frames,
                fps=10,
                codec="libx264"
            )

            snapshots = output / stem
            snapshots.mkdir()

            for t in range(0, len(frames), 10):
                imageio.imwrite(
                    snapshots / f"step_{t:02d}.png",
                    frames[t]
                )

            final_t = len(frames) - 1

            imageio.imwrite(
                snapshots / f"step_{final_t:02d}.png",
                frames[-1]
            )

        rows.append({
            "episode": i,
            "scenario_seed": scenario_seed,
            "training_seed": seed,
            "sigma": sigma,
            "episode_return": episode_return,
            "final_success": final_success,
            "ever_success": int(any(success_history)),
            "episode_length": len(success_history),
            "video": video_name,
            "selection_reason": ";".join(reasons)
        })

        print(
            f"Episode {i + 1:02d}/{args.episodes}: "
            f"seed={scenario_seed}, "
            f"success={final_success}, "
            f"return={episode_return:.2f}, "
            f"video={video_name or 'not selected'}",
            flush=True
        )

    with (output / "episode_results.csv").open(
        "w", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)

    mean_success = np.mean(
        [r["final_success"] for r in rows]
    )

    mean_return = np.mean(
        [r["episode_return"] for r in rows]
    )

    print("\n===== QUALITATIVE EVALUATION SUMMARY =====")
    print(f"Noise: {sigma:.2f}")
    print(f"Training seed: {seed}")
    print(f"Mean success: {mean_success:.1%}")
    print(f"Mean return: {mean_return:.2f}")
    print(f"Results directory: {output}")

finally:
    env.close()
