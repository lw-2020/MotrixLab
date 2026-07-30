"""Evaluate Pendulum checkpoints on identical initial states without rendering."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from skrl.utils import set_seed

from motrix_envs import registry as env_registry
from motrix_rl.skrl.torch import wrap_env
from motrix_rl.skrl.torch.train.ppo import Trainer, _add_runtime_config


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "homework" / "hw4" / "pendulum_policy_evaluation.json"
POLICIES = {
    "original_total_energy": ROOT
    / "runs/pendulum/skrl/26-07-11_17-45-47-161943_PPO/checkpoints/agent_5000.pt",
    "potential_only": ROOT / "runs/pendulum/skrl/26-07-11_17-57-26-019306_PPO/checkpoints/agent_5000.pt",
    "phase_blended_pilot": ROOT
    / "runs/pendulum/skrl/26-07-22_00-06-46-511644_PPO/checkpoints/agent_5000.pt",
    "phase_blended_guarded": ROOT
    / "runs/pendulum/skrl/26-07-22_00-18-28-431542_PPO/checkpoints/agent_5000.pt",
    "stage_b_physical_kinetic": ROOT
    / "runs/pendulum/skrl/26-07-22_23-00-31-048934_PPO/checkpoints/agent_5000.pt",
    "stage_b_physical_kinetic_best": ROOT
    / "runs/pendulum/skrl/26-07-22_23-00-31-048934_PPO/checkpoints/best_agent.pt",
    "misconfigured_legacy_energy_gated_velocity": ROOT
    / "runs/pendulum/skrl/26-07-22_23-29-19-390316_PPO/checkpoints/agent_5000.pt",
    "misconfigured_legacy_energy_gated_velocity_best": ROOT
    / "runs/pendulum/skrl/26-07-22_23-29-19-390316_PPO/checkpoints/best_agent.pt",
    "stage_c_gated_velocity": ROOT
    / "runs/pendulum/skrl/26-07-22_23-34-28-370669_PPO/checkpoints/agent_5000.pt",
    "stage_c_gated_velocity_best": ROOT
    / "runs/pendulum/skrl/26-07-22_23-34-28-370669_PPO/checkpoints/best_agent.pt",
    "stage_d_double_energy_reward": ROOT
    / "runs/pendulum/skrl/26-07-22_23-49-53-628414_PPO/checkpoints/agent_5000.pt",
    "stage_d_double_energy_reward_best": ROOT
    / "runs/pendulum/skrl/26-07-22_23-49-53-628414_PPO/checkpoints/best_agent.pt",
    "stage_e_kinetic_0_5": ROOT
    / "runs/pendulum/skrl/26-07-22_23-58-09-434806_PPO/checkpoints/agent_5000.pt",
    "stage_e_kinetic_0_5_best": ROOT
    / "runs/pendulum/skrl/26-07-22_23-58-09-434806_PPO/checkpoints/best_agent.pt",
    "stage_h_ungated_double_energy": ROOT
    / "runs/pendulum/skrl/26-07-23_00-24-21-056117_PPO/checkpoints/agent_5000.pt",
    "stage_h_ungated_double_energy_best": ROOT
    / "runs/pendulum/skrl/26-07-23_00-24-21-056117_PPO/checkpoints/best_agent.pt",
    "stage_i_sharpened_upright": ROOT
    / "runs/pendulum/skrl/26-07-23_00-31-03-720757_PPO/checkpoints/agent_5000.pt",
    "stage_i_sharpened_upright_best": ROOT
    / "runs/pendulum/skrl/26-07-23_00-31-03-720757_PPO/checkpoints/best_agent.pt",
    **{
        f"stage_i_sharpened_upright_{timestep}": ROOT
        / f"runs/pendulum/skrl/26-07-23_00-31-03-720757_PPO/checkpoints/agent_{timestep}.pt"
        for timestep in (2000, 2500, 3000, 3500, 4000, 4500)
    },
    "stage_j2_linear_energy": ROOT
    / "runs/pendulum/skrl/26-07-23_00-45-49-838289_PPO/checkpoints/agent_5000.pt",
    "stage_j2_linear_energy_best": ROOT
    / "runs/pendulum/skrl/26-07-23_00-45-49-838289_PPO/checkpoints/best_agent.pt",
    "stage_k2_combined_sharpening": ROOT
    / "runs/pendulum/skrl/26-07-23_00-50-02-056032_PPO/checkpoints/agent_5000.pt",
    "stage_k2_combined_sharpening_best": ROOT
    / "runs/pendulum/skrl/26-07-23_00-50-02-056032_PPO/checkpoints/best_agent.pt",
    **{
        f"stage_k2_combined_sharpening_{timestep}": ROOT
        / f"runs/pendulum/skrl/26-07-23_00-50-02-056032_PPO/checkpoints/agent_{timestep}.pt"
        for timestep in (1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500)
    },
}
SEED = 42
NUM_ENVS = 256
EPISODE_STEPS = 400
EVALUATION_START_STEP = 200
UPRIGHT_ANGLE_RADIANS = float(np.deg2rad(8.0))
STABLE_ANGULAR_VELOCITY = 1.0
CAPTURE_HOLD_STEPS = 20
CTRL_DT_SECONDS = 0.025
# Fixed evaluation constants for the current pendulum model. Keeping these
# outside the reward implementation makes the cross-reward metric independent.
PENDULUM_HINGE_INERTIA = 0.251
PENDULUM_GRAVITATIONAL_ENERGY_SCALE = 4.905


def evaluate(policy_path: Path) -> dict[str, float]:
    set_seed(SEED)
    trainer = Trainer("pendulum", sim_backend="np", cfg_override={"num_envs": NUM_ENVS})
    rlcfg = trainer._rlcfg
    raw_env = env_registry.make("pendulum", sim_backend="np", num_envs=NUM_ENVS)
    env = wrap_env(raw_env)
    models = trainer._make_model(env, rlcfg)
    ppo_cfg = _add_runtime_config(rlcfg.runner.agent.to_dict(), env)
    agent = trainer._make_agent(models, env, ppo_cfg, rlcfg.runner.memory)
    agent.load(str(policy_path))

    angles = []
    angular_velocities = []
    normalized_energy_errors = []
    actions_abs = []
    rewards = []
    stable_masks = []
    full_angular_velocities = []
    full_stable_masks = []

    with torch.no_grad():
        obs, _ = env.reset()
        for step in range(EPISODE_STEPS - 1):
            outputs = agent.act(obs, timestep=0, timesteps=0)
            actions = outputs[-1].get("mean_actions", outputs[0])
            obs, reward, _, _, _ = env.step(actions)
            obs_np = obs.detach().cpu().numpy()
            action_np = actions.detach().cpu().numpy()[:, 0]
            angle = np.arctan2(obs_np[:, 1], obs_np[:, 0])
            angular_velocity = obs_np[:, 2]
            kinetic_energy = 0.5 * PENDULUM_HINGE_INERTIA * angular_velocity**2
            potential_energy = PENDULUM_GRAVITATIONAL_ENERGY_SCALE * (1.0 + np.cos(angle))
            normalized_energy = (kinetic_energy + potential_energy) / (
                2.0 * PENDULUM_GRAVITATIONAL_ENERGY_SCALE
            )
            stable = (np.abs(angle) <= UPRIGHT_ANGLE_RADIANS) & (
                np.abs(angular_velocity) <= STABLE_ANGULAR_VELOCITY
            )
            full_angular_velocities.append(np.abs(angular_velocity))
            full_stable_masks.append(stable)

            if step + 1 < EVALUATION_START_STEP:
                continue

            angles.append(np.abs(angle))
            angular_velocities.append(np.abs(angular_velocity))
            normalized_energy_errors.append(np.abs(normalized_energy - 1.0))
            actions_abs.append(np.abs(action_np))
            rewards.append(reward.detach().cpu().numpy()[:, 0])
            stable_masks.append(stable)

    angle_values = np.stack(angles)
    velocity_values = np.stack(angular_velocities)
    energy_error_values = np.stack(normalized_energy_errors)
    action_values = np.stack(actions_abs)
    reward_values = np.stack(rewards)
    stable_values = np.stack(stable_masks)
    stable_fraction_per_env = np.mean(stable_values, axis=0)
    full_velocity_values = np.stack(full_angular_velocities)
    full_stable_values = np.stack(full_stable_masks)

    capture_steps = np.full(NUM_ENVS, EPISODE_STEPS, dtype=np.int64)
    for start in range(full_stable_values.shape[0] - CAPTURE_HOLD_STEPS + 1):
        holds = np.all(full_stable_values[start : start + CAPTURE_HOLD_STEPS], axis=0)
        newly_captured = holds & (capture_steps == EPISODE_STEPS)
        capture_steps[newly_captured] = start + 1
    capture_times = capture_steps * CTRL_DT_SECONDS
    captured = capture_steps < EPISODE_STEPS
    max_velocity_per_env = np.max(full_velocity_values, axis=0)

    return {
        "mean_abs_angle_rad": float(np.mean(angle_values)),
        "p95_abs_angle_rad": float(np.percentile(angle_values, 95)),
        "mean_abs_angular_velocity_rad_s": float(np.mean(velocity_values)),
        "p95_abs_angular_velocity_rad_s": float(np.percentile(velocity_values, 95)),
        "max_abs_angular_velocity_rad_s": float(np.max(full_velocity_values)),
        "p95_env_max_abs_angular_velocity_rad_s": float(np.percentile(max_velocity_per_env, 95)),
        "mean_abs_normalized_energy_error": float(np.mean(energy_error_values)),
        "mean_abs_action": float(np.mean(action_values)),
        "mean_reward_under_stage_k2_function": float(np.mean(reward_values)),
        "stable_upright_fraction": float(np.mean(stable_values)),
        "env_success_rate_80_percent_stable": float(np.mean(stable_fraction_per_env >= 0.8)),
        "capture_rate_20_steps": float(np.mean(captured)),
        "mean_capture_time_s_capped": float(np.mean(capture_times)),
        "p95_capture_time_s_capped": float(np.percentile(capture_times, 95)),
    }


def main() -> None:
    missing = [str(path) for path in POLICIES.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing policy checkpoints: {missing}")

    results = {
        "protocol": {
            "seed": SEED,
            "num_envs": NUM_ENVS,
            "episode_steps": EPISODE_STEPS,
            "evaluation_start_step": EVALUATION_START_STEP,
            "upright_angle_threshold_rad": UPRIGHT_ANGLE_RADIANS,
            "stable_angular_velocity_threshold_rad_s": STABLE_ANGULAR_VELOCITY,
            "capture_hold_steps": CAPTURE_HOLD_STEPS,
            "control_timestep_seconds": CTRL_DT_SECONDS,
            "uncaptured_time_capped_at_seconds": EPISODE_STEPS * CTRL_DT_SECONDS,
            "deterministic_mean_actions": True,
            "evaluation_reward": "Stage K2 coefficient 0.5, global velocity cost, 2x linear energy reward, upright^4",
        },
        "policies": {
            name: {"checkpoint": str(path.relative_to(ROOT)), **evaluate(path)}
            for name, path in POLICIES.items()
        },
    }
    OUTPUT.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
