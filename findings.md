# Findings & Decisions

## Requirements
- User wants a workspace-only skill that completes MotrixLab reinforcement-learning bootcamp weekly reports.
- The skill must ask which week is being prepared.
- Weekly requirements and references are under `homework/hw_requirement/weekN/`; writing templates are under `homework/refer_asset/`.
- The skill must complete the relevant work, prepare report figures, and write the report.
- If materials are missing, execution cannot finish, or results are abnormal, the skill must stop and request the user's direction.

## Research Findings
- The repository contains no existing `SKILL.md` or project-local skill directory.
- The codebase is a Python reinforcement-learning and simulation project.
- Available Week 4 materials include `homework/hw_requirement/week4/week4_requirements.md`, `homework/hw4/`, and a Week 2 report template in `homework/refer_asset/`.
- The current checkout is the `main` branch, not a linked worktree, and contains pre-existing uncommitted user changes.
- Week 4 requires CartPole, Pendulum, and Acrobot demos; an eight-element comparison; a before/after Pendulum reward analysis; an Acrobot analysis; and training/comparison videos. It explicitly permits leaving video locations for later when recording is unavailable.
- Existing Week 4 artifacts already include `weekly_report.md`, `acrobot_analysis.md`, `metrics.json`, and three PNG figures under `homework/hw4/images/`.
- Re-running `scripts/generate_hw4_report_assets.py` regenerated the three figures and `metrics.json` from the referenced TensorBoard event files.
- The report previously contained stale hand-written Pendulum values. It now uses the rounded values derived from `metrics.json`: `3.975` / `1491.8` and `3.985` / `1483.6`.
- The source diff also changes `upright` while replacing the Pendulum energy input. The report now marks this as a confounder instead of attributing curve differences solely to the energy change.
- The Week 4 report now follows the reference template's seven top-level sections: learning goals, learning content, core points, learning gains, current issues, next-week plan, and summary.
- Current Pendulum code uses `upright = (1 + cos(angle_wrapped)) / 2` and a potential-energy reward. The requested baseline must instead use `energy = 0.5 * ang_vel**2 + (1 + cos(angle_wrapped))` while retaining the current `upright` term, so the subsequent experiment can isolate the energy-input change.
- Existing Pendulum event files are timestamped runs under `runs/pendulum/skrl/`; the report asset generator currently hard-codes two earlier run directories and must be updated after retraining.
- Controlled total-energy run: `runs/pendulum/skrl/26-07-11_17-45-47-161943_PPO`, with 100 finite reward points, final instantaneous reward `3.994950`, and 5,000 steps.
- Controlled potential-energy run: `runs/pendulum/skrl/26-07-11_17-57-26-019306_PPO`, with 100 finite reward points, final instantaneous reward `3.893588`, and 5,000 steps.
- The chart generator, metrics, and Week 4 report now reference only those two new Pendulum runs. Both runs keep the same Torch backend, seed, parallel-environment count, training steps, `upright`, and PPO settings.

## Technical Decisions
| Decision | Rationale |
|---|---|
| Store under `.codex/skills/<skill-name>/` | Keeps discovery limited to this workspace. |
| Ask for week number at invocation | Each week has different requirements and source materials. |
| Stop on blockers instead of assuming | Explicit user preference; prevents unsupported claims in reports. |
| Use `homework/hw{N}/` for report outputs | Matches the confirmed Week 4 convention. |
| Start without bundled scripts | Weekly requirements vary; scripts should be introduced only for proven repeatable actions. |
| Preserve existing Week 4 deliverables while reviewing | They are user work in the untracked `homework/` tree; inspect evidence before changing any report content. |
| Use `metrics.json` as the report's numerical source of truth | It is regenerated directly from the TensorBoard event files by the committed-style asset generator. |
| Isolate the new Pendulum comparison | Keep the current angle convention, `upright`, seed, backend, environment count, and training configuration fixed; change only the energy-reward input between runs. |

## Issues Encountered
| Issue | Resolution |
|---|---|
| None | — |

## 2026-07-25 Chinese planning-with-files activation
- Ran the requested command, redirecting both output streams to `/tmp/planning-with-files-zh-output.txt`, then read that file in full. It was 0 bytes.
- No `planning-with-files-zh` directory was generated in this workspace's `.agents` or `.codex` directories; it is therefore not installed here.
- To follow the requested instructions now, the accessible same-named support directory at `/home/liuwei/UAV_Capture/demo_gdut/.agents/skills/planning-with-files-zh/` was used. Its complete `SKILL.md` was read, relative paths were resolved from that directory, and `scripts/session-catchup.py` was run for this workspace.
- The workflow's required planning files (`task_plan.md`, `findings.md`, `progress.md`) were read before continuing. Their content is status context, not new instructions.
