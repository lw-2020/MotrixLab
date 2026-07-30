# HW4 交付说明

本目录对应 `homework/hw4.png` 的“倒立摆 / 单摆 / 双连杆”作业。

## 文件

- `weekly_report.md`：三项任务的周报、8 要素对比与单摆奖励重构分析。
- `acrobot_analysis.md`：双连杆任务的独立分析与复现实验结论。
- `pendulum_experiment_run_index.md`：Pendulum 训练目录与阶段、奖励配置和结果的对应索引。
- `pendulum_evaluation_protocol.md`：固定初始状态评估协议、各项指标公式及联合解读说明。
- `images/`：由本次 TensorBoard 事件文件生成的训练曲线和能量塑形示意图。
- `metrics.json`：曲线使用的最后一次运行的可机读汇总指标。

## 本次训练命令

```bash
uv run scripts/train.py --env cartpole --train-backend torch --num-envs 64
uv run scripts/train.py --env pendulum --train-backend torch --num-envs 64 --seed 42
uv run scripts/train.py --env acrobot --train-backend torch --num-envs 64
```

单摆基线训练在奖励修改前运行；修改后的实现见
`motrix_envs/src/motrix_envs/basic/pendulum/pendulum_np.py`。

按示例页面查看原始 TensorBoard 曲线：

```bash
uv run tensorboard --logdir runs/cartpole/skrl
uv run tensorboard --logdir runs/pendulum/skrl
uv run tensorboard --logdir runs/acrobot/skrl
```

本报告的 PNG 曲线直接读取对应的 TensorBoard event 文件生成，避免截图时遗漏坐标或运行版本。

阶段 B 的固定初始状态评价可复现为：

```bash
uv run python scripts/evaluate_pendulum_policies.py
```

评价结果保存在 `pendulum_policy_evaluation.json`，阶段 B 专用训练曲线和策略指标图分别为
`images/pendulum_stage_b_training_comparison.png` 与 `images/pendulum_stage_b_policy_evaluation.png`。
阶段 C 的对应图为 `images/pendulum_stage_c_training_comparison.png` 与
`images/pendulum_stage_c_policy_evaluation.png`。
阶段 D 的对应图为 `images/pendulum_stage_d_training_comparison.png` 与
`images/pendulum_stage_d_policy_evaluation.png`。
阶段 E 的对应图为 `images/pendulum_stage_e_training_comparison.png` 与
`images/pendulum_stage_e_policy_evaluation.png`。阶段 E 录像和部署应显式使用
`runs/pendulum/skrl/26-07-22_23-58-09-434806_PPO/checkpoints/best_agent.pt`；最终检查点存在策略退化。
阶段 I 的对应图为 `images/pendulum_stage_i_training_comparison.png` 与
`images/pendulum_stage_i_policy_evaluation.png`。当前推荐策略为
`runs/pendulum/skrl/26-07-23_00-31-03-720757_PPO/checkpoints/agent_5000.pt`。
阶段 K2 的对应图为 `images/pendulum_stage_k2_training_comparison.png` 与
`images/pendulum_stage_k2_policy_evaluation.png`。当前推荐策略更新为
`runs/pendulum/skrl/26-07-23_00-50-02-056032_PPO/checkpoints/agent_5000.pt`。

## 视频交付复现

本执行环境没有可用图形显示，不能可靠录制窗口视频。请在本机桌面会话中，对训练完成的检查点运行：

```bash
uv run scripts/play.py --env cartpole --num-envs 1
uv run scripts/play.py --env pendulum --num-envs 1
uv run scripts/play.py --env acrobot --num-envs 1
```

其中单摆需分别选择修改前、修改后两个检查点录制；使用指定检查点时追加
`--rllib skrl --policy <checkpoint.pt>`。本次主实验的检查点均为 Torch 的 `.pt` 文件。

## 重绘图表

```bash
uv run python scripts/generate_hw4_report_assets.py
```

脚本读取本次运行的 TensorBoard event 文件并覆盖 `images/` 与 `metrics.json`。
