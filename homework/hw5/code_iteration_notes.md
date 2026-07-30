# Franka Lift Cube 代码迭代说明

> 更新时间：2026-07-24  
> 对比基准：当前 `HEAD`（`1d90325`）中的原始实现  
> 当前工作区：`v0.3.0-3-g1d90325-dirty`  
> 说明：本文描述当前工作区尚未提交的 Week 5 改动。设计动机与已验证事实分开陈述，训练效果需由 A/B/C 对照实验最终确认。

## 1. 改动范围

本轮与 `franka-lift-cube` 直接相关的修改涉及三个文件：

| 文件 | 改动 | 目的 |
| --- | --- | --- |
| [`franka_lift_cube_np.py`](../../motrix_envs/src/motrix_envs/manipulation/franka_lift_cube/franka_lift_cube_np.py) | 扩展 `reset` 状态、重构 `_compute_reward`、增加日志指标 | 修正抬升判据，引入归一化进度和目标静止奖励，使奖励分项可解释、可观测 |
| [`franka_lift_cube.py`](../../motrix_rl/src/motrix_rl/tasks/franka_lift_cube.py) | Torch 默认训练步数由 100k 增至 150k | 满足“尝试增大训练步数”的作业要求 |
| [`scripts/train.py`](../../scripts/train.py) | 增加 `--timesteps` 参数 | 在不反复修改配置文件的情况下执行 100k/150k 受控对照 |

没有修改任务的动作空间、观测空间、终止条件、物理模型和 Torch PPO 网络结构。JAX 配置仍为 100k；本次正式实验指定 Torch 后端。

## 2. `reset` 部分的改动

### 2.1 原始实现

原始 `reset` 只在 `info` 中保存动作、目标命令和夹爪动作：

```python
info = {
    "current_actions": ...,
    "last_actions": ...,
    "commands": self._generated_commands(num_reset),
    "current_gripper_action": ...,
}
```

这足以计算原奖励，但不能表达“相对本次 episode 初始状态的抬升高度”和“相对初始目标距离的搬运进度”。

### 2.2 当前实现

当前实现先生成每个环境的目标，并在正向运动学完成后读取方块实际初始位置：

```python
commands = self._generated_commands(num_reset)
cube_pos = self._cube.get_pose(data)[:, :3]
command_cube_max_length = np.maximum(
    np.linalg.norm(cube_pos - commands, axis=-1),
    np.finfo(np.float32).eps,
)
```

然后新增四类 `info` 状态：

| 字段 | 形状 | 作用 | 为什么在 `reset` 中保存 |
| --- | --- | --- | --- |
| `commands` | `(N, 3)` | 每个并行环境的目标位置 | 后续观测与奖励共用同一目标，避免重复生成 |
| `command_cube_max_length` | `(N,)` | reset 时方块到目标的初始距离 `d0` | 给当前距离 `dt` 提供每个 episode 的归一化基准 |
| `initial_cube_height` | `(N,)` | reset 后方块中心高度 `z0` | 用 `z(t)-z0` 计算真实抬升量，而不是使用世界坐标绝对高度 |
| `Reward`、`metrics` | 字典 | 奖励分项与任务指标容器 | 保证 reset 后信息结构存在，后续由 `_compute_reward` 填充并交给训练器记录 |

分母使用 `max(d0, float32_eps)` 是数值保护：若目标恰好与初始方块位置重合，仍不会出现除零、`Inf` 或 `NaN`。

### 2.3 为什么必须保存初始高度

原代码使用：

```text
lifted_old = cube_z > 0.04 m
```

但 reset 时方块中心的绝对高度已经是 `0.05 m`。因此方块仍放在桌面时，`0.05 > 0.04` 已成立，会被错误标记为抬升成功。

当前实现改为：

```text
h_lift(t) = z_cube(t) - z_cube(0)
lifted(t) = h_lift(t) > 0.04 m
```

这样“抬升 4 cm”与方块在世界坐标系中的初始高度解耦，也能适应初始高度以后发生变化的情况。

## 3. `_compute_reward` 部分的改动

### 3.1 原奖励结构与问题

原始奖励可写为：

```text
r_old = 1.5*r_reach
      + 30*I_lifted*I_hand_near
      + (10*r_coarse)^2
      + (20*r_fine)^2
      + (10*r_close)^2
      + 200*r_close
      - lambda_a*||a_t-a_(t-1)||^2
      - lambda_v*||dq||^2
```

其中 `lambda_a` 和 `lambda_v` 在全局步数 20k 后由 `1e-4` 跳变为 `1e-1`。

主要问题如下：

1. 原绝对高度判据会把桌面状态误认为已抬升。
2. 多个“权重乘奖励”的结果再次平方，造成奖励尺度很大，分项贡献难以直观比较。
3. 只根据当前绝对距离 shaping，没有针对不同初始目标距离进行归一化。
4. 到达目标后没有明确鼓励低速保持，策略可能高速经过目标区域。
5. 原环境没有输出分项奖励和任务成功指标，仅看 total reward 难以定位训练失败原因。

### 3.2 接近奖励

接近奖励的函数形式保持不变，只把权重从 `1.5` 改为 `1.0`：

```text
d_hand = ||p_cube-p_hand||
r_reach = 1-tanh(d_hand/0.1)
```

它在夹爪接近方块时趋近 1，为抓取前阶段提供稠密信号。降低权重是为了让接近阶段不压过后续的抬升和搬运目标。

### 3.3 抬升奖励

抬升奖励由“绝对高度超过阈值”改为“相对 reset 高度超过 4 cm”：

```text
r_lifted = I(h_lift>0.04)*I(d_hand<0.05)
```

权重由 `30` 改为 `10`。保留手与方块接近门控，减少通过碰撞或其他偶然方式让方块升高获得奖励的机会。

### 3.4 归一化目标进度奖励

设 `d0` 为 reset 时方块到目标的距离，`dt` 为当前距离：

```text
rho(t) = dt / max(d0, epsilon)
r_progress = [1-tanh(rho(t)/0.4)]*I_lifted
```

其设计意图是让不同初始距离的 episode 具有相近的尺度：

- `dt` 接近 `d0` 时，剩余比例约为 1，奖励较低；
- `dt` 接近 0 时，奖励趋近 1；
- 只有实际抬升后才开放该项，避免方块停在桌面上仅因目标较近而持续获益。

需要准确理解其边界：`rho(t)` 是“剩余距离比例”，真正越接近越大的量是外层的 `1-tanh(...)`。该奖励只评价当前状态，不是严格的逐步进展差分 `d_(t-1)-dt`；当前实现也没有裁剪 `rho`，方块远离目标时该项会趋近 0，但不会变成负奖励。

### 3.5 粗跟踪与近目标奖励

当前保留两种不同空间尺度的目标奖励：

```text
r_tracking = [1-tanh(dt/0.3)]*I_lifted*I_grasped
r_reaching = [1-tanh(dt/0.05)]*I(dt<0.2)*I_grasped
```

其中：

```text
I_grasped = I(d_hand<0.02)
```

- `r_tracking` 在较大范围内引导已抓取、已抬升的方块靠近目标；
- `r_reaching` 只在目标 20 cm 内开启，并用更小的 `0.05` 尺度增强近目标分辨率；
- 原来的 sigmoid 项和三个平方项被移除，改为线性加权，便于解释每项贡献。

`I_grasped` 不是接触传感器或夹持力判据，只是“手和方块距离小于 2 cm”的几何近似，因此任务成功率也必须结合实际播放视频验证。

### 3.6 到达后静止奖励

新增目标区域和低关节速度联合奖励：

```text
target_reached = I(dt<0.04)
r_still = [1-tanh(||dq||^2/0.4)]*target_reached*I_grasped
```

只有方块进入目标 4 cm 范围且手仍接近方块时，该项才生效。关节速度越低，奖励越接近 1。设计目的是区分“高速穿过目标”与“到达后稳定保持”。

### 3.7 动作、速度与关节姿态约束

当前三个惩罚项为：

```text
p_action = -lambda_a*||a_t-a_(t-1)||^2
p_velocity = -lambda_v*||dq||^2
p_posture = -0.01*||q-q_default||^2
```

新增 `p_posture` 是为了抑制机械臂为追逐 shaping reward 长期偏离默认姿态。动作变化惩罚鼓励控制连续，速度惩罚限制剧烈运动。

当前课程式权重为：

```text
lambda_a = lambda_v = 1e-4, count < 10k
lambda_a = lambda_v = 1e-1, count >= 10k
```

设计意图是先弱约束探索，随后加强平滑性。但 10k 时有 1000 倍的非连续跳变，可能导致已形成的策略突然面对不同的优化目标。它仍是当前方案的重要风险点，后续应结合 reward 分项曲线检查是否在 10k 附近出现回报骤降。

### 3.8 当前总奖励

修改后的总奖励为线性加权和：

```text
r_new = 1*r_reach
      + 10*r_lifted
      + 100*r_progress
      + 20*r_tracking
      + 220*r_reaching
      + 50*r_still
      - lambda_a*||a_t-a_(t-1)||^2
      - lambda_v*||dq||^2
      - 0.01*||q-q_default||^2
```

与原公式相比，新的优势在于每项单位和理论范围更容易理解，并可直接从 TensorBoard 查看各项贡献。由于公式和奖励尺度已改变，不能用 A、B、C 三组的最大 total reward 直接判断策略优劣；应比较固定评估协议下的抬升率、目标成功率、方块目标距离和稳定保持表现。

## 4. 日志与评价指标改动

当前实现把九个加权分项及 total reward 写入：

```python
state.info["Reward"] = {**reward_terms, "total": reward}
```

Torch PPO 训练器会对这些字段记录瞬时和 episode 累积的 `max/min/mean`。另外写入五个与奖励尺度相对独立的任务指标：

| 指标 | 定义 | 用途 |
| --- | --- | --- |
| `hand_cube_distance_m` | 手到方块距离 | 判断是否完成接近/近似抓持 |
| `cube_target_distance_m` | 方块到目标距离 | 直接评价搬运误差 |
| `cube_lift_height_m` | 方块相对初始高度 | 判断真实抬升量 |
| `lifted_fraction` | `h_lift>0.04` 的并行环境比例 | 评价抬升阶段成功率 |
| `target_success_fraction` | 抬升、手方块接近且目标误差小于 4 cm | 单步目标成功比例 |

`target_success_fraction` 是单步判据，不包含“连续保持若干步”的要求。若需要评价稳定抓取，应在独立评估脚本中增加连续成功时长或末段目标占有率。

## 5. 训练配置和命令行改动

### 5.1 Torch 默认训练步数

`FrankaLiftPPOTorch` 的 `trainer.timesteps` 从 `100000` 改为 `150000`，其余 Torch PPO 参数保持不变。JAX 配置没有同步增加，确保本次作业的改动集中于指定的 Torch 后端。

### 5.2 `--timesteps` 覆盖参数

训练入口新增：

```bash
--timesteps=<训练步数>
```

它映射到：

```python
rl_override["runner.trainer.timesteps"] = _TIMESTEPS.value
```

因此可在同一份修改版源码上执行：

```bash
# B：修改奖励，100k，用于隔离奖励函数的影响
uv run scripts/train.py --env franka-lift-cube --train-backend torch \
  --num-envs 256 --seed 42 --timesteps 100000

# C：修改奖励，150k，用于评价延长训练的影响
uv run scripts/train.py --env franka-lift-cube --train-backend torch \
  --num-envs 256 --seed 42 --timesteps 150000
```

这样 B 与 C 除训练步数外使用同一代码和配置，减少手工改配置带来的实验污染。

## 6. 当前验证状态

已完成的代码级验证：

- Python 语法检查通过；
- `git diff --check` 通过；
- 4 个并行环境 reset 后连续执行 3 步，观测、reward 和 metrics 均无 `NaN/Inf`；
- reset 后初始 `lifted_fraction=0`，说明绝对高度误判已修复；
- SKRL Torch wrapper 一步集成验证通过，reward 形状为 `(4,1)`，`Reward` 和 `metrics` 能进入训练信息链路。

正式训练状态：

| 组别 | 奖励版本 | 步数 | 状态 |
| --- | --- | ---: | --- |
| A | 历史原始奖励 | 100k | 已完成，Torch CPU，run `26-07-24_20-27-20-665061_PPO` |
| B | 当前进度型奖励 | 100k | 已按用户要求暂停，尚未启动 |
| C | 当前进度型奖励 | 150k | 已按用户要求暂停，尚未启动 |

A 组从隔离的 v0.3.0 源码运行，不受当前工作区奖励修改影响。当前机器的 NVIDIA 驱动不可用，因此 A 使用 Torch CPU；B/C 若继续，也应保持相同设备、并行环境数和 seed 以维持对照公平性。

## 7. 设计风险与后续验证重点

1. **奖励尺度变化**：A 与 B/C 的 reward 数值不可直接横向比较，必须使用任务指标。
2. **10k 惩罚突变**：动作和速度惩罚突然放大 1000 倍，可能造成策略退化，应重点检查 10k 前后曲线。
3. **进度定义并非差分**：当前 `r_progress` 是归一化状态奖励，不保证每一步都比上一步更接近目标。
4. **抓持是几何近似**：`d_hand<0.02` 不等价于稳定双指接触，需要视频或接触指标复核。
5. **成功是单步判据**：当前成功率没有要求连续保持，独立评估应增加持续成功时间。
6. **训练尚未闭环**：B/C 未运行前，只能确认实现可执行，不能宣称奖励重构优于历史基线。

后续恢复实验时，应先完成 B，再完成 C；随后对三个 checkpoint 使用相同初始状态做确定性播放，比较抬升成功率、目标成功率、目标距离分位数、连续保持时间和动作平滑度，并把结果同步到第五周周报。
