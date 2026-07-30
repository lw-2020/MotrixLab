# 第五周学习周报｜Franka 机械臂抓取与抽屉操作

> 学习周期：第五周  
> 学习主题：机械臂控制、抓取与接触操作  
> 学习内容：Franka Lift Cube 奖励函数审计与进度型重构、训练步数扩展、Franka Open Cabinet 强化学习八要素分析  
> 学习目标：理解多阶段机械臂任务的奖励塑形方法，建立不依赖总 reward 的抓取评价协议，并比较自由空间抓取与受约束抽屉操作的任务差异。

> 实验状态说明：奖励重构、任务指标日志和环境级验证已经完成。2026-07-24 检查时 `nvidia-smi` 无法连接驱动，且 PyTorch 报告 `cuda_available=False`，因此修改前后正式 Torch 训练、TensorBoard 曲线和对比视频尚未生成。本文明确保留补充位置，不把环境验证写成训练收敛结果。

# 一、本周主要学习目标

| 学习目标 | 具体说明 | 当前状态 |
| --- | --- | --- |
| 理解 Lift Cube 控制任务 | 从观测、动作、动力学、奖励和成功判据分析抓取与搬运流程 | 已完成 |
| 重构奖励函数 | 新增相对进度、目标附近静止和关节姿态约束，修正抬升判据 | 已完成 |
| 增加训练步数 | Torch 配置从 100k 增至 150k，其他 PPO 参数保持不变 | 配置完成，训练待补 |
| 建立任务级评价 | 记录距离、抬升率、成功率及各奖励分项，避免只比较总 reward | 已完成 |
| 研究打开抽屉任务 | 整理 Franka Open Cabinet 的强化学习八要素并与 Lift Cube 对比 | 已完成 |
| 输出曲线和视频 | 提取 TensorBoard 曲线并录制修改前后策略 | 待 CUDA 恢复 |

# 二、本周学习内容整理

## 01｜Franka Lift Cube：任务与原始奖励审计

Franka Lift Cube 使用 7 自由度 Panda 机械臂和二指夹爪。策略需要完成“接近方块、闭合夹爪、抬离桌面、移动至三维目标、稳定保持”的连续阶段。环境实现见 [franka_lift_cube_np.py](../../motrix_envs/src/motrix_envs/manipulation/franka_lift_cube/franka_lift_cube_np.py)，Torch PPO 配置见 [franka_lift_cube.py](../../motrix_rl/src/motrix_rl/tasks/franka_lift_cube.py)。

### 原始奖励结构

修改前的主要奖励可概括为：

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

其中跟踪项只有在方块抬升且手与方块足够接近时才开启。这种设计能够提供阶段性引导，但审计发现四个问题：

1. 多个加权项整体平方，使总 reward 尺度达到数百，训练曲线难以直接解释。
2. 奖励主要依赖当前距离，没有显式利用“相对初始状态取得了多少进展”。
3. 到达目标后缺少明确的低速稳定奖励，策略可能经过目标但不能静止保持。
4. 原代码用绝对高度 `cube_z > 0.04m` 判断抬升，但 reset 后方块中心初始就在 `z=0.05m`，桌面静止状态会被误判为已抬升。

此外，原环境没有把各奖励分项和任务成功指标写入 TensorBoard。即使总 reward 上升，也无法判断提升来自接近、抬升、目标到达还是单纯的权重尺度变化。

## 02｜Lift Cube：进度型奖励函数重构

### 1. 修正抬升量定义

将绝对高度改为相对每次 reset 的高度：

```text
h_lift(t) = z_cube(t) - z_cube(0)
lifted(t) = h_lift(t) > 0.04 m
```

这样只有方块相对桌面初始状态真正上升超过 4cm 才算完成抬升阶段。

### 2. 归一化进度奖励

设 reset 时方块到目标的距离为 `d0`，当前距离为 `dt`：

```text
remaining_ratio(t) = dt / max(d0, epsilon)
r_progress(t) = 1 - tanh(remaining_ratio(t) / 0.4)
```

参考代码将中间变量称为 `command_progress`，但 `dt/d0` 实际表示剩余距离比例。真正的进度奖励是经过 `1-tanh(...)` 转换后的结果：初始时比例约为 1，奖励很小；方块接近目标时比例趋近 0，奖励趋近 1。

与直接使用绝对距离相比，归一化后的奖励能让远目标和近目标拥有更接近的学习尺度。不过它仍是状态势函数，不等于严格的逐步进展量 `d_(t-1)-dt`，因此需要结合目标成功率判断是否真正改善轨迹。

### 3. 目标跟踪和到达奖励

```text
r_tracking = (1-tanh(dt/0.3))*I_lifted*I_grasped
r_reaching = (1-tanh(dt/0.05))*I(dt<0.2)*I_grasped
```

其中 `I_grasped` 使用手到方块距离 `<0.02m` 的几何近似。粗跟踪项负责较大范围搬运，近目标项在 20cm 内提供更陡的目标分辨率。

### 4. 到达后静止奖励

```text
r_still = (1-tanh(||dq||^2/0.4))*I(dt<0.04)*I_grasped
```

这一项把“进入目标区”和“低速保持”绑定，减少高速穿越目标所获得的虚假成功。

### 5. 修改后的总奖励

```text
r_new = 1*r_reach
      + 10*I_lifted*I_hand_near
      + 100*r_progress
      + 20*r_tracking
      + 220*r_reaching
      + 50*r_still
      - lambda_a*||a_t-a_(t-1)||^2
      - lambda_v*||dq||^2
      - 0.01*||q-q_default||^2
```

与原设计相比，新公式改用线性加权和，新增进度、静止和关节姿态项，并显式修复抬升判据。动作变化和关节速度惩罚仍采用课程参考中的阶段权重：前 10k 步为 `1e-4`，之后为 `1e-1`。

### 6. TensorBoard 分项与任务指标

修改版通过 `state.info["Reward"]` 记录 10 个分项，通过 `state.info["metrics"]` 记录：

| 指标 | 含义 |
| --- | --- |
| `hand_cube_distance_m` | 夹爪中心到方块距离 |
| `cube_target_distance_m` | 方块到命令目标的距离 |
| `cube_lift_height_m` | 相对 reset 的抬升高度 |
| `lifted_fraction` | 并行环境中抬升超过 4cm 的比例 |
| `target_success_fraction` | 同时满足抬升、抓持近似和目标误差小于 4cm 的比例 |

这些指标与 reward 权重无关，适合用于修改前后任务效果比较。

## 03｜训练设计与当前验证结果

### 受控实验设计

为了分离“奖励修改”和“训练时间增加”的影响，正式实验应包含三组，而不是只比较原始 100k 与修改后 150k：

| 组别 | 奖励 | Torch 步数 | 作用 |
| --- | --- | ---: | --- |
| A | 原始奖励 | 100k | 修改前基线 |
| B | 进度型奖励 | 100k | 单独判断奖励重构效果 |
| C | 进度型奖励 | 150k | 判断延长训练是否继续改善 |

三组统一使用 SKRL PPO、Torch、seed 42、相同并行环境数和网络结构。当前修改版 Torch 配置已经从 `100000` 增至 `150000`，JAX 配置保持不变。

### 已完成的环境验证

在 4 个并行环境上执行 reset 和 3 次零动作步进，结果如下：

| 检查项 | 结果 |
| --- | --- |
| 观测形状 | `(4,36)`，符合代码定义 |
| 奖励分项 | 10 项，全部为每环境一维数组 |
| 任务指标 | 5 项，全部为每环境一维数组 |
| 数值有限性 | 观测、reward、metrics 均无 NaN/Inf |
| 初始抬升率 | 0，未再把桌面状态误判为 lifted |
| 初始成功率 | 0 |

该验证只说明环境实现能够运行，不说明策略已经学会抓取。

### 正式训练结果位置

> **待补充：TensorBoard A/B/C 训练曲线**  
> 目标文件：`images/franka_lift_cube_training_comparison.png`

| 组别 | 最终平均 return | 抬升率 | 目标成功率 | P95 目标距离 | 结论 |
| --- | ---: | ---: | ---: | ---: | --- |
| A 原始 100k | 待训练 | 待训练 | 待训练 | 待训练 | 待补充 |
| B 修改 100k | 待训练 | 待训练 | 待训练 | 待训练 | 待补充 |
| C 修改 150k | 待训练 | 待训练 | 待训练 | 待训练 | 待补充 |

不能直接比较 A、B、C 的总 reward 数值，因为奖励公式和理论上限已经改变。结论优先依据固定初始状态下的目标成功率、末端距离和稳定保持时间。

### 对比视频位置

> **待补充：修改前视频** `videos/franka_lift_cube_baseline.mp4`  
> **待补充：修改后视频** `videos/franka_lift_cube_progress_reward.mp4`

两段视频应使用同一 seed 和初始状态。仓库自带官方视频仅用于理解任务，不作为本次实验结果。

## 04｜Franka Open Cabinet：打开抽屉任务研究

打开抽屉环境实现见 [franka_open_cabinet_np.py](../../motrix_envs/src/motrix_envs/manipulation/franka_open_cabinet/franka_open_cabinet_np.py)。任务不是单纯让末端到达空间点，而是要求机械臂接近把手、匹配姿态、闭合夹爪、建立接触并沿抽屉滑动方向持续拉动。

### 奖励结构

```text
r_drawer = 10*(1-tanh(d_handle/0.1))
         + quaternion_similarity
         + conditional_gripper_reward
         + 20*(exp(open_distance)-1)
         + finger_geometry_penalty
         - action_and_velocity_costs
```

当抽屉已经移动但末端距离把手超过 3cm 时，代码取消抽屉打开奖励。这一门控用于抑制撞击柜体或推抽屉侧面等投机行为，要求打开进度与把手附近接触同时成立。

## 05｜两个任务的强化学习八要素比较

本报告沿用第四周定义，将八要素统一为：控制目标、观测、动作、初始分布、转移/动力学、奖励、终止条件、算法与评估。

| 要素 | Franka Lift Cube | Franka Open Cabinet |
| --- | --- | --- |
| 1. 控制目标 | 抓住随机桌面方块并搬运到随机三维目标，最后稳定保持 | 接近并抓住顶部抽屉把手，沿滑轨方向拉开抽屉 |
| 2. 观测 | 36 维：9 维关节位置、9 维速度、7 维方块位姿、3 维目标位置、8 维历史动作 | 25 维：8 维关节位置、8 维速度、7 维末端到把手相对位姿、抽屉位置和速度 |
| 3. 动作 | 8 维：7 个关节位置增量和 1 个概率夹爪动作 | 8 维：7 个关节位置增量和 1 个概率夹爪动作 |
| 4. 初始分布 | 机械臂默认姿态加噪声；方块和目标位置随机 | 机械臂默认姿态加噪声；柜体固定、抽屉从关闭位置开始 |
| 5. 转移/动力学 | 自由空间到接触抓取，再搬运自由物体；方块具有 6D 刚体运动 | 把手接触后受抽屉滑动关节约束，需要持续施力且避免脱手 |
| 6. 奖励 | 接近、相对抬升、目标进度、粗/细目标跟踪、静止保持和控制惩罚 | 接近把手、姿态匹配、条件夹爪、抽屉位移、非法打开门控和控制惩罚 |
| 7. 终止 | 方块掉落、关节或方块速度异常、2.5s 时间上限 | 末端越过安全边界、关节速度异常、7s 时间上限 |
| 8. 算法与评估 | PPO；抬升率、目标成功率、目标距离、保持时间、动作平滑性 | PPO；把手到达率、有效抓持率、抽屉打开距离、接触保持率、非法打开率 |

### 核心差异

1. **目标对象不同**：Lift Cube 操作自由刚体，Drawer 操作受单自由度滑轨约束的机构。
2. **接触持续性不同**：Lift Cube 抓稳后可以自由搬运；Drawer 必须在拉动过程中持续维持把手接触和正确受力方向。
3. **目标随机性不同**：Lift Cube 的方块和命令位置随机；Drawer 的柜体固定，但接触几何和轨迹约束更强。
4. **奖励作弊方式不同**：Lift Cube 可能靠近但不抓、抬起后不保持；Drawer 可能碰撞其他部位把抽屉推开，因此需要接触门控。
5. **评价重点不同**：Lift Cube 关注三维目标精度和稳定悬停；Drawer 关注打开位移、抓持连续性和约束方向上的有效操作。

# 三、本周核心要点总结

1. 机械臂任务通常包含多个阶段，单一末端距离不足以表达完整抓取目标。
2. 奖励权重变化会改变 return 尺度，修改前后必须使用独立任务指标比较。
3. “进度奖励”需要明确归一化基准；本任务以 reset 时的初始距离作为尺度。
4. 抬升高度必须相对初始桌面高度定义，不能把绝对世界坐标直接当作抬升量。
5. 进入目标区不等于稳定完成，目标附近仍需要速度或持续保持条件。
6. 抽屉任务的关键不是单次接触，而是沿机构约束方向维持抓持并持续施力。

# 四、本周学习收获

- 能够从源码核对观测、动作、奖励门控和终止条件，而不是只依赖说明文档。
- 能够把大尺度复合 reward 拆分为可解释的阶段项，并建立独立任务指标。
- 理解了自由物体抓取与受约束机构操作在接触动力学和评价方式上的差异。
- 建立了 A/B/C 实验结构，可分别判断奖励重构和训练时长的贡献。

# 五、当前不足与问题

1. NVIDIA 驱动当前不可通信，修改前后正式 Torch 训练尚未完成。
2. 没有历史 Franka checkpoint，无法直接补录原始奖励视频。
3. Lift Cube 当前方块 x/y 在一次 reset 中先采单个值再复制到全部并行环境，环境间初始方块位置缺乏多样性；为避免扩大本次奖励对照变量，尚未修改。
4. 夹爪动作采用 Bernoulli 随机开闭，即使播放均值策略也仍包含环境侧随机性，视频复现需要固定 seed 并重复多回合。
5. 本地 Lift Cube 文档把 36 维观测索引写到了 41；本文以源码的 `9+9+7+3+8=36` 为准。

# 六、后续执行计划

GPU 恢复后按以下顺序完成：

```bash
# A：在干净 v0.3.0 源码副本中运行原始奖励 100k
uv run scripts/train.py --env franka-lift-cube --train-backend torch --num-envs 256 --seed 42 --timesteps 100000

# B：当前进度奖励100k，用于奖励单变量对照
uv run scripts/train.py --env franka-lift-cube --train-backend torch --num-envs 256 --seed 42 --timesteps 100000

# C：当前提交的进度奖励150k正式实验
uv run scripts/train.py --env franka-lift-cube --train-backend torch --num-envs 256 --seed 42 --timesteps 150000

uv run tensorboard --logdir runs/franka-lift-cube
```

训练完成后显式播放指定 checkpoint，避免自动选择错误 run：

```bash
uv run scripts/play.py \
  --env franka-lift-cube \
  --rllib skrl \
  --policy runs/franka-lift-cube/skrl/<run>/checkpoints/best_agent.pt \
  --num-envs 1 \
  --seed 42
```

评价优先级为：目标成功率、末段稳定占用率、P95 方块目标距离、抬升率、动作平滑性，最后才比较各自奖励定义下的 return。

# 七、本周总结

本周完成了 Franka Lift Cube 与 Open Cabinet 两个任务的源码级分析，并按课程参考将 Lift Cube 从大尺度平方奖励重构为包含相对进度、目标附近静止和姿态约束的线性组合奖励。环境级验证证明新实现数值和接口正确，也修复了桌面方块被误判为已抬升的问题。由于 CUDA 驱动当前不可用，正式训练曲线和视频仍是明确的未完成交付项；恢复 GPU 后需执行 A/B/C 三组受控实验，再依据任务成功指标完成最终结论。

## 参考资料

- [MotrixLab：Franka 抓取立方体](../../docs/source/zh_CN/user_guide/demo/franka_lift_cube.md)
- [MotrixLab：Franka 打开抽屉](../../docs/source/zh_CN/user_guide/demo/franka_open_cabinet.md)
- [第五周作业要求](../hw_requirement/week5/week5_requirements.md)
- [课程机械臂与抓取 Demo 讲解](https://github.com/Xbotics-Embodied-AI-club/Motphys-Xbotics-Robot-Rl-Sim-Training-Camp/blob/main/docs/%E5%BC%BA%E5%8C%96%E5%AD%A6%E4%B9%A0%E4%B8%8EMotrixLab%E5%85%A5%E9%97%A8/%E7%BA%BF%E4%B8%8A%E8%A7%86%E9%A2%91%E6%95%99%E6%A1%88/10-%E6%9C%BA%E6%A2%B0%E8%87%82%E4%B8%8E%E6%8A%93%E5%8F%96Demo%E8%AE%B2%E8%A7%A3.md)
