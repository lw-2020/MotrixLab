# Pendulum Reward Retraining Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce a controlled Pendulum comparison in which the baseline uses total energy with `1 + cos(angle_wrapped)` and the modification uses potential energy only, then regenerate the Week 4 report assets.

**Architecture:** Keep the current angle convention and all PPO settings fixed. Train the total-energy baseline first, then replace only the `energy_reward` input with potential energy, train again, and update the chart generator to use the two newly created TensorBoard run directories.

**Tech Stack:** Python, NumPy, MotrixLab NpEnv, SKRL PPO Torch, TensorBoard event files, Pillow chart generator, Markdown report.

## Global Constraints

- Keep `upright = (1.0 + np.cos(angle_wrapped)) * 0.5` unchanged in both runs.
- Use `uv run scripts/train.py --env pendulum --train-backend torch --num-envs 64 --seed 42` for both runs.
- Keep `runner.trainer.timesteps = 5000`; do not modify PPO hyperparameters.
- Make the second run differ only by replacing total energy with potential energy.
- Use only the two new event directories in the Pendulum comparison figure and metrics.
- Stop and ask the user if either training produces non-finite values or no TensorBoard event file.

---

### Task 1: Train the corrected total-energy baseline

**Files:**

- Modify: `motrix_envs/src/motrix_envs/basic/pendulum/pendulum_np.py`
- Create: a new timestamped directory under `runs/pendulum/skrl/`

- [ ] **Step 1: Run the pre-change formula check (RED)**

```bash
rg -F 'energy = 0.5 * ang_vel**2 + (1.0 + np.cos(angle_wrapped))' motrix_envs/src/motrix_envs/basic/pendulum/pendulum_np.py
```

Expected: non-zero exit because the file still contains the potential-energy version.

- [ ] **Step 2: Implement the total-energy baseline**

Replace the energy block with:

```python
energy = 0.5 * ang_vel**2 + (1.0 + np.cos(angle_wrapped))
energy_target = 2.0
energy_reward = reward_utils.tolerance(
    energy,
    bounds=(energy_target, energy_target),
    margin=2.0,
    value_at_margin=0.1,
    sigmoid="gaussian",
)
```

- [ ] **Step 3: Verify the baseline formula (GREEN)**

Run the Step 1 command again. Expected: exit 0.

- [ ] **Step 4: Train the baseline**

```bash
uv run scripts/train.py --env pendulum --train-backend torch --num-envs 64 --seed 42
```

Expected: a new `runs/pendulum/skrl/*_PPO/` directory containing an `events.out.tfevents.*` file; training completes 5,000 steps without NaN.

### Task 2: Train the potential-energy modification

**Files:**

- Modify: `motrix_envs/src/motrix_envs/basic/pendulum/pendulum_np.py`
- Create: a second timestamped directory under `runs/pendulum/skrl/`

- [ ] **Step 1: Run the potential-energy formula check (RED)**

```bash
rg -F 'potential_energy = 1.0 + np.cos(angle_wrapped)' motrix_envs/src/motrix_envs/basic/pendulum/pendulum_np.py
```

Expected: non-zero exit because the total-energy baseline is active.

- [ ] **Step 2: Implement only the potential-energy replacement**

Replace the baseline input with:

```python
potential_energy = 1.0 + np.cos(angle_wrapped)
energy_target = 2.0
energy_reward = reward_utils.tolerance(
    potential_energy,
    bounds=(energy_target, energy_target),
    margin=2.0,
    value_at_margin=0.1,
    sigmoid="gaussian",
)
```

- [ ] **Step 3: Verify the modification formula (GREEN)**

Run the Step 1 command again. Expected: exit 0. Also verify the `upright` line remains unchanged.

- [ ] **Step 4: Train the modification**

```bash
uv run scripts/train.py --env pendulum --train-backend torch --num-envs 64 --seed 42
```

Expected: a second new event directory, 5,000 steps, and no non-finite reward values.

### Task 3: Regenerate evidence and update the Week 4 report

**Files:**

- Modify: `scripts/generate_hw4_report_assets.py`
- Modify: `homework/hw4/metrics.json`
- Modify: `homework/hw4/images/pendulum_reward_comparison.png`
- Modify: `homework/hw4/images/three_demo_learning_curves.png`
- Modify: `homework/hw4/weekly_report.md`

- [ ] **Step 1: Set `RUNS` to the two new Pendulum directories**

Replace only `RUNS["Pendulum (original)"]` and `RUNS["Pendulum (potential energy)"]` with the two newly observed timestamped directories; retain the existing CartPole and Acrobot paths.

- [ ] **Step 2: Regenerate charts and metrics**

```bash
uv run python scripts/generate_hw4_report_assets.py
```

Expected: exit 0 and overwrite the three PNG files plus `metrics.json`.

- [ ] **Step 3: Update the report from generated metrics**

Replace the Pendulum table values and comparison paragraph with values from `metrics.json`. Remove the prior caveat about a changed `upright` term; retain the limitation that policy video and upright-occupancy statistics are required for visual-performance claims.

- [ ] **Step 4: Verify the delivered comparison**

Run:

```bash
rg -F 'upright = (1.0 + np.cos(angle_wrapped)) * 0.5' motrix_envs/src/motrix_envs/basic/pendulum/pendulum_np.py
python3 /home/liuwei/.codex/skills/.system/skill-creator/scripts/quick_validate.py .codex/skills/rl-weekly-report
```

Expected: the source preserves the fixed angle convention. Skip the second command if the project-local skill directory has not been created; it is not a report precondition.
