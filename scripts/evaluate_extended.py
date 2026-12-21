import argparse
import csv
import hashlib
import json
import random
import sys
from pathlib import Path

import gym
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
parser.add_argument("--episodes", type=int, default=100)
parser.add_argument("--start-seed", type=int, default=500000)
parser.add_argument(
    "--output-dir",
    type=Path,
    default=Path("results/raw/extended_evaluation")
)

args = parser.parse_args()

assert args.episodes > 0

run = args.run_dir.resolve()
checkpoint = run / "model/weights_ep1000.pth"

assert checkpoint.is_file()

run_info = (run / "run_info.txt").read_text()
assert "Finished:" in run_info

cfg = OmegaConf.load(run / ".hydra/config.yaml")
cfg.device = "cpu"

assert cfg.task == "NeedlePick-v0"
assert cfg.n_train_steps == 50000

training_seed = int(cfg.seed)
sigma = float(cfg.agent.guidance_noise_std)

output = ROOT / args.output_dir / run.name
output.mkdir(parents=True, exist_ok=False)

set_seed_everywhere(training_seed)

env = gym.make(cfg.task)

try:
    env.seed(training_seed)
    env.action_space.seed(training_seed)

    env_params = get_env_params(env, cfg)

    sampler = get_buffer_sampler(
        env, cfg.agent.sampler
    )

    agent = make_agent(
        env_params,
        sampler,
        cfg.agent
    )

    saved = torch.load(
        checkpoint,
        map_location="cpu",
        weights_only=False
    )

    agent.load_state_dict(saved["state_dict"])

    agent.o_norm = saved["o_norm"]
    agent.g_norm = saved["g_norm"]

    assert int(saved["global_step"]) == 50000

    episode_rows = []
    step_rows = []

    for i in range(args.episodes):

        scenario_seed = args.start_seed + i

        np.random.seed(scenario_seed)
        random.seed(scenario_seed)

        env.seed(scenario_seed)
        env.action_space.seed(scenario_seed)

        obs = env.reset()

        initial_observation = {
            key: np.asarray(obs[key]).tolist()
            for key in (
                "observation",
                "achieved_goal",
                "desired_goal"
            )
        }

        episode_return = 0.0
        success_history = []
        goal_distances = []
        first_success_step = None

        initial_distance = float(
            np.linalg.norm(
                obs["achieved_goal"] -
                obs["desired_goal"]
            )
        )

        step_rows.append({
            "training_seed": training_seed,
            "sigma": sigma,
            "scenario_seed": scenario_seed,
            "step": 0,
            "goal_distance": initial_distance,
            "success": "",
            "reward": ""
        })

        for step in range(
            1, env_params["max_timesteps"] + 1
        ):

            with torch.no_grad():
                action = agent.get_action(
                    obs, noise=False
                )

            obs, reward, done, info = env.step(action)

            success = int(bool(info["is_success"]))

            distance = float(
                np.linalg.norm(
                    obs["achieved_goal"] -
                    obs["desired_goal"]
                )
            )

            assert np.isfinite(distance)

            episode_return += float(reward)

            success_history.append(success)
            goal_distances.append(distance)

            if success and first_success_step is None:
                first_success_step = step

            step_rows.append({
                "training_seed": training_seed,
                "sigma": sigma,
                "scenario_seed": scenario_seed,
                "step": step,
                "goal_distance": distance,
                "success": success,
                "reward": float(reward)
            })

            if done:
                break

        assert len(success_history) == 50

        final_success = success_history[-1]
        ever_success = int(any(success_history))

        episode_rows.append({
            "training_seed": training_seed,
            "sigma": sigma,
            "scenario_seed": scenario_seed,
            "episode_length": len(success_history),
            "episode_return": episode_return,
            "final_success": final_success,
            "ever_success": ever_success,
            "transient_success": int(
                ever_success and not final_success
            ),
            "first_success_step": first_success_step,
            "initial_goal_distance": initial_distance,
            "final_goal_distance": goal_distances[-1],
            "mean_goal_distance": float(
                np.mean(goal_distances)
            ),
            "initial_observation": json.dumps(
                initial_observation
            )
        })

        print(
            f"Episode {i+1}/{args.episodes} | "
            f"Scenario {scenario_seed} | "
            f"Success {final_success} | "
            f"Return {episode_return:.2f}",
            flush=True
        )

    for filename, rows in (
        ("episode_results.csv", episode_rows),
        ("step_results.csv", step_rows)
    ):

        with (output / filename).open(
            "w", newline=""
        ) as f:

            writer = csv.DictWriter(
                f, fieldnames=list(rows[0].keys())
            )

            writer.writeheader()
            writer.writerows(rows)

    metadata = {
        "task": str(cfg.task),
        "training_seed": training_seed,
        "guidance_noise_std": sigma,
        "training_steps": 50000,
        "evaluation_episodes": args.episodes,
        "start_seed": args.start_seed,
        "end_seed": (
            args.start_seed + args.episodes - 1
        ),
        "exploration_noise": False,
        "checkpoint": str(
            checkpoint.relative_to(ROOT)
        ),
        "checkpoint_sha256": hashlib.sha256(
            checkpoint.read_bytes()
        ).hexdigest()
    }

    (output / "metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )

    print("\n===== EXTENDED EVALUATION SUMMARY =====")

    print(f"Training seed: {training_seed}")
    print(f"Guidance noise: {sigma:.2f}")

    print(
        "Mean final success:",
        f"{np.mean([r['final_success'] for r in episode_rows]):.1%}"
    )

    print(
        "Mean return:",
        f"{np.mean([r['episode_return'] for r in episode_rows]):.2f}"
    )

    print(f"Results directory: {output}")

finally:
    env.close()
