# 单摆训练示例

单摆（Pendulum）是经典的单关节摆起并倒立保持任务，目标是用一个电机扭矩把摆甩起并稳定在倒立位置。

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

## 任务描述

单摆由一段杆体和一个铰接关节组成，关节由单个电机驱动（gear 可配置）。电机施加的扭矩使摆杆在平面内旋转，实现从任意初始角度的摆起、倒立和保持。关节力矩受限于 ctrlrange，通过控制扭矩大小与方向，策略需要完成能量累积（swing-up）并在倒立位置维持平衡，同时抑制角速度带来的震荡。

---

## 动作空间

| 项目     | 详情                            |
| -------- | ------------------------------- |
| **类型** | `Box(-1.0, 1.0, (1,), float32)` |
| **维度** | 1                               |

---

## 观察空间

| 项目     | 详情                            |
| -------- | ------------------------------- |
| **类型** | `Box(-inf, inf, (3,), float32)` |
| **维度** | 3                               |

顺序：`cos(theta), sin(theta), 角速度`。

---

## 奖励设计

-   坐标约定：`theta = 0` 为倒立，`theta = +/-pi` 为自然下垂
-   倒立奖励：使用 `3 * ((1 + cos(theta)) / 2)^4` 提高顶点附近的角度区分度
-   总能量塑形：当前阶段 K2 使用 `0.5 * omega^2 + 1 + cos(theta)`，并使其接近目标值 `2`
-   能量容差：阶段 K2 使用 `linear`，使顶点附近的能量奖励损失由 `O(theta^4)` 恢复为 `O(theta^2)`
-   能量奖励权重：当前实验使用 `2.0 * energy_reward`
-   速度惩罚：在全角度范围施加 `0.2 * omega^2`
-   控制惩罚：`ctrl^2` 和 `(ctrl - prev_ctrl)^2`，抑制过猛动作和控制抖动

当前模型由 `I / (2*m*g*l)` 得到的物理归一化动能系数约为 `0.02559`；阶段 K2 使用的 `0.5` 是经验奖励塑形系数，不应解释为物理归一化值。阶段 I 用 upright 四次方解决角度项过平；阶段 K2 再将能量 tolerance 从 Gaussian 改为 linear。Gaussian 在目标中心斜率为零，与顶点附近 `E-E*=O(theta^2)` 复合后产生 `O(theta^4)` 奖励损失；linear tolerance 则保持 `O(theta^2)`。在 seed 42、64 环境和 5000 步训练中，阶段 K2 从第 1000 步到最终检查点连续九次达到 100% 成功率；最终 P95 角度为 1.26°，平均捕获时间为 2.58 秒。当前结果仍需多随机种子验证。

---

## 初始状态

-   角度随机于 `[-pi, pi]`
-   角速度小噪声（如配置）
-   控制历史 `prev_ctrl` 初始化为 0

## Episode 终止条件

-   无跌倒终止；仅 NaN 检查
-   Episode 长度由 `max_episode_seconds` 限制

---

### 1. 环境预览

```bash
uv run scripts/view.py --env pendulum
```

### 2. 开始训练

```bash
# 默认参数训练
uv run scripts/train.py --env pendulum --train-backend torch

# 自定义并行环境数
uv run scripts/train.py --env pendulum --train-backend torch --num-envs 1024

# 开启训练时渲染
uv run scripts/train.py --env pendulum --train-backend torch --render
```

### 3. 查看训练进度

```bash
uv run tensorboard --logdir runs/pendulum
```

### 4. 测试训练结果

```bash
# 自动寻找最新/最优策略（推荐）
uv run scripts/play.py --env pendulum

# 手动指定策略文件
uv run scripts/play.py --env pendulum --policy runs/pendulum/nn/best_policy.pickle
```

> **提示**：策略默认在 `runs/pendulum/` 下自动发现，可用 `--policy` 手动指定。

---

## 配置参数

### 环境配置（示例）

```{literalinclude} ../../../../motrix_envs/src/motrix_envs/basic/pendulum/cfg.py
:language: python
:start-after: '# -- docs-tag-start: pendulum-env-cfg --'
:end-before: '# -- docs-tag-end: pendulum-env-cfg --'
```

### 训练配置（示例 PPO）

```{literalinclude} ../../../../motrix_rl/src/motrix_rl/tasks/pendulum.py
:language: python
:start-after: '# -- docs-tag-start: pendulum-train-cfg --'
:end-before: '# -- docs-tag-end: pendulum-train-cfg --'
```

---

## 预期训练结果

1. 摆能主动摆起并停留在倒立附近
2. 倒立处的震荡由角速度与控制变化惩罚抑制
