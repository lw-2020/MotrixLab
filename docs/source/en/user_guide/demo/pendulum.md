# Pendulum

Pendulum is a single-joint swing-up and balance task. The goal is to swing the pole up and keep it inverted using one motor torque.

```{video} /_static/videos/pendulum.mp4
:poster: _static/images/poster/pendulum.jpg
:nocontrols:
:autoplay:
:playsinline:
:muted:
:loop:
:width: 100%
```

---

## Task Description

A single-link pendulum with one hinge joint is driven by a single motor (configurable gear). The motor’s torque rotates the rod in a plane, enabling swing-up from arbitrary initial angles, inverted balance, and maintenance. Torque is limited by the actuator ctrlrange; by modulating its magnitude and direction, the policy must accumulate energy to swing up and stabilize near the inverted position while damping angular-velocity-induced oscillations.

## Action Space

| Item          | Details                         |
| ------------- | ------------------------------- |
| **Type**      | `Box(-1.0, 1.0, (1,), float32)` |
| **Dimension** | 1                               |

---

## Observation Space

| Item          | Details                         |
| ------------- | ------------------------------- |
| **Type**      | `Box(-inf, inf, (3,), float32)` |
| **Dimension** | 3                               |

Order: `cos(theta), sin(theta), angular velocity`.

---

## Reward Function Design

-   Coordinate convention: `theta = 0` is upright and `theta = +/-pi` is hanging down
-   Upright reward: use `3 * ((1 + cos(theta)) / 2)^4` to sharpen angular discrimination near the top
-   Total-energy shaping: Stage K2 currently uses `0.5 * omega^2 + 1 + cos(theta)` and targets the value `2`
-   Energy tolerance: Stage K2 uses `linear`, changing the near-upright energy-reward loss from `O(theta^4)` to `O(theta^2)`
-   Energy reward weight: the current experiment uses `2.0 * energy_reward`
-   Velocity penalty: apply `0.2 * omega^2` globally
-   Control penalties: `ctrl^2` and `(ctrl - prev_ctrl)^2` reduce aggressive actuation and control chatter

The physically normalized coefficient obtained from `I / (2*m*g*l)` is approximately `0.02559`; the Stage K2 value `0.5` is an empirical reward-shaping coefficient and must not be interpreted as the physical normalization. Stage I used the fourth power of upright to sharpen the angular target. Stage K2 additionally replaced Gaussian energy tolerance with linear tolerance. A Gaussian has zero slope at its center; composed with `E-E*=O(theta^2)` near upright, it produces an `O(theta^4)` reward loss. Linear tolerance retains an `O(theta^2)` loss. With seed 42, 64 environments, and 5,000 training steps, all nine checkpoints from step 1,000 through the final checkpoint reached 100% success. The final checkpoint had a 1.26-degree P95 angle and a 2.58-second mean capture time. Multiple-seed validation is still required.

---

## Initial State

-   Angle randomized in `[-pi, pi]`
-   Angular velocity small random noise (if configured)
-   Control history (`prev_ctrl`) reset to zero

## Episode Termination Conditions

-   No fall/angle termination; only NaN check
-   Episode length limited by `max_episode_seconds`

---

### 1. Environment Preview

```bash
uv run scripts/view.py --env pendulum
```

### 2. Start Training

```bash
# Train with default parameters
uv run scripts/train.py --env pendulum --train-backend torch

# Customize parallel environments
uv run scripts/train.py --env pendulum --train-backend torch --num-envs 1024

# Enable rendering during training
uv run scripts/train.py --env pendulum --train-backend torch --render
```

### 3. View Training Progress

```bash
uv run tensorboard --logdir runs/pendulum
```

### 4. Test Training Results

```bash
# Auto-discover best policy (recommended)
uv run scripts/play.py --env pendulum

# Manually specify a policy file
uv run scripts/play.py --env pendulum --policy runs/pendulum/nn/best_policy.pickle
```

> **Tip**: Policies are auto-selected from `runs/pendulum/`. You can override with `--policy`.

---

## Configuration Parameters

### Environment Configuration

```python
@dataclass
class PendulumEnvCfg(EnvCfg):
    model_file: str = ".../pendulum.xml"  # MJCF model (gear=5)
    max_episode_seconds: float = 20.0
    sim_dt: float = 0.0125
    ctrl_dt: float = 0.025
```

### Training Configuration (PPO example)

```python
@rlcfg("pendulum")
@dataclass
class PendulumPPO(PPOCfg):
    seed: int = 42
    max_env_steps: int = 10_000_000
    num_envs: int = 1024
    learning_rate: float = 3e-4
    rollouts: int = 32
    learning_epochs: int = 5
    mini_batches: int = 4
    policy_hidden_layer_sizes: tuple[int, ...] = (64, 64)
    value_hidden_layer_sizes: tuple[int, ...] = (64, 64)
```

---

## Expected Training Results

1. Pendulum can swing up and stay near inverted
2. Oscillation around upright is reduced by angular-velocity and control-change penalties
