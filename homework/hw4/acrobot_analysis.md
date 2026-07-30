# Acrobot 双关节机械臂控制任务分析

## 任务建模

Acrobot 由两根串联摆杆组成，只有肘关节有电机。策略不能直接驱动肩关节，必须通过肘部扭矩与连杆耦合积累能量，再让末端进入目标区域。这比单摆多一个未直接驱动的自由度，也比 CartPole 少了“杆倒即终止”的直接学习信号。

## 强化学习 8 要素

| 要素 | 设计 |
| --- | --- |
| 目标 | 让末端 `tip` 进入目标 site 周围半径 `0.2` 的区域，并尽量稳定停留 |
| 观测 | `[cos(q1), cos(q1+q2), sin(q1), sin(q1+q2), dq1, dq2]`，共 6 维，避免角度 `2pi` 跳变 |
| 动作 | 一维连续肘关节控制，先裁剪到 `[-1,1]` 再写入 actuator |
| 初始状态 | `q1,q2 ~ Uniform(-pi, pi)`，两关节速度为 0，因此覆盖任意起摆相位 |
| 动力学 | 两摆杆强耦合；肘部力矩改变两杆角加速度，目标需要先摆动再到达 |
| 奖励 | 目标区基础奖励、目标区持续 `0.1`、距离塑形、超过阈值的角速度惩罚 |
| 终止 | 时间上限 `10 s`、NaN；每个控制周期为 `0.02 s`，理论上一个 episode 最多 500 步 |
| 算法/评价 | PPO；应报告进目标率、平均末端距离、目标区停留步数、动作能量与数值稳定性 |

## 本次运行与曲线解读

本次执行：

```bash
uv run scripts/train.py --env acrobot --train-backend torch --num-envs 64
```

训练器完成 29,000 steps，TensorBoard 全程没有 NaN。瞬时平均奖励从 `-0.0111` 提升至 `0.5010`，最终 episode return 为 `202.99`，episode 长度为 `500`，正好达到 10 秒时间上限。相对于单摆，曲线提升更慢，符合其欠驱动、耦合动力学和目标更稀疏的特点。

![Acrobot 曲线](images/three_demo_learning_curves.png)

上图第三个子图显示 Torch 训练的完整有限曲线。奖励在中后期仍有波动，说明策略尚未完全稳定；但没有数值发散，且 episode 已能运行到时间上限。最终是否可靠进入目标区域，仍应结合渲染视频和末端到目标距离统计确认。

## Torch 后端与复现

本作业正式采用 Torch，而非自动选择的 JAX。训练入口在检测到两种后端都可用时会优先选择 JAX，因此必须显式给出 `--train-backend torch`。使用 Torch 的理由是：该后端在本次 64 环境、29,000 步的 Acrobot 实验中全程保持有限值，并输出了可播放的 `.pt` 检查点。

建议按以下顺序复现：

```bash
# 首选：在 GPU 上使用文档默认并行规模
uv run scripts/train.py --env acrobot --train-backend torch

# 仅用于调试渲染，不应作为最终吞吐量配置
uv run scripts/train.py --env acrobot --train-backend torch --num-envs 64 --render
```

验收条件是：29,000 步内无 NaN、episode 长度接近 500、目标区停留步数和成功率上升。若仍出现不稳定，应在 PPO 更新后记录 policy/value loss、`log_std`、动作最大绝对值和观测是否有限，然后每次只改变一个超参数进行排查。
