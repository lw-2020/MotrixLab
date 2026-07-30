# 第二周学习周报｜MotrixLab 系统配置

> 学习周期：第二周 学习主题：MotrixLab 系统配置与训练流程 学习内容：05 配置系统、06 注册系统、07 训练流程 学习目标：理解 MotrixLab 中环境配置、训练配置、注册机制和训练入口之间的协作关系，掌握从环境名称到训练执行、日志记录和模型保存的完整链路。

# 一、本周主要学习目标

第二周的学习重点从第一周的“框架认知”进一步进入 MotrixLab 的“系统配置与运行机制”。

本周主要目标如下：

| 学习目标       | 具体说明                                                     |
| -------------- | ------------------------------------------------------------ |
| 理解配置系统   | 掌握 EnvCfg 与 RLCfg 的职责分工，理解环境配置和训练配置为什么要解耦 |
| 理解注册系统   | 掌握环境配置、环境实现和 RL 配置如何通过注册机制接入框架     |
| 理解训练流程   | 理解从 [train.py](http://train.py) 启动训练到模型保存的完整过程 |
| 建立系统调用链 | 能够把“配置 → 注册 → 环境创建 → 训练执行 → 日志保存”串起来   |
| 形成调试思路   | 训练报错时能判断问题出在配置、注册、环境创建还是训练执行阶段 |

# 二、本周学习内容整理

## 05｜配置系统：环境配置与训练配置怎么协作

1. ### 本节学习重点

本节主要学习 MotrixLab 中两类核心配置：

| 配置类型       | 作用                               |
| -------------- | ---------------------------------- |
| EnvCfg         | 管理环境、任务和物理仿真相关参数   |
| RLCfg / PPOCfg | 管理强化学习算法和训练过程相关参数 |

本节最重要的理解是：

> EnvCfg 管任务和仿真，RLCfg 管算法和训练；二者解耦，实验才清晰、可复现、可扩展。

1. ### EnvCfg 的职责

EnvCfg 是环境配置，主要描述“环境怎么运行”和“任务是什么”。

MotrixLab\motrix_envs\src\motrix_envs\base.py

EnvCfg 通常包含：

| 参数类别     | 示例                                    | 作用                         |
| ------------ | --------------------------------------- | ---------------------------- |
| 模型文件     | model_file                              | 指定机器人或任务模型         |
| 仿真步长     | sim_dt                                  | 控制物理仿真的内部时间步长   |
| 控制步长     | ctrl_dt                                 | 控制策略动作作用到环境的频率 |
| episode 时长 | max_episode_seconds / max_episode_steps | 限制一轮任务最长时间         |
| 渲染设置     | render_spacing                          | 控制可视化间隔               |
| 初始状态     | init_state                              | 定义 reset 后的初始状态      |
| 奖励配置     | reward_config                           | 管理奖励项和权重             |
| 控制配置     | control_config                          | 管理动作尺度、控制方式等     |
| 随机化配置   | noise_config / domain_rand_config       | 管理 reset 噪声和域随机化    |
| 传感器配置   | sensor                                  | 管理观测和传感器信息         |

一句话总结：

> EnvCfg 负责定义任务条件和仿真条件，不应该混入学习率、rollout、mini-batch 等算法训练参数。

1. ### RLCfg 的职责

RLCfg 是训练配置，主要描述“策略怎么训练”。

MotrixLab\motrix_rl\src\motrix_rl\base.py

RLCfg / PPOCfg 通常包含：

| 参数类别        | 示例                                                 | 作用                         |
| --------------- | ---------------------------------------------------- | ---------------------------- |
| 随机种子        | seed                                                 | 控制实验随机性，便于复现     |
| 并行环境数量    | num_envs                                             | 控制训练时并行采样数量       |
| 最大训练步数    | max_env_steps                                        | 控制训练总时长               |
| checkpoint 间隔 | check_point_interval                                 | 控制模型保存频率             |
| 网络结构        | policy_hidden_layer_sizes / value_hidden_layer_sizes | 控制策略网络和价值网络规模   |
| rollout 长度    | rollouts                                             | 控制每次更新前采集多少步数据 |
| 学习轮数        | learning_epochs                                      | 控制每批数据训练几轮         |
| mini-batch 数量 | mini_batches                                         | 控制每轮更新的数据划分       |
| 折扣因子        | discount_factor                                      | 控制未来奖励的重要程度       |
| 学习率          | learning_rate                                        | 控制网络参数更新速度         |
| PPO 裁剪        | ratio_clip / value_clip                              | 限制策略更新幅度             |
| 熵损失          | entropy_loss                                         | 鼓励探索                     |
| reward 缩放     | rewards_shaper_scale                                 | 调整奖励尺度                 |

一句话总结：

> RLCfg 负责定义训练算法怎么运行，不应该写机器人模型、任务目标和奖励公式。

1. ### EnvCfg 与 RLCfg 为什么要解耦

EnvCfg 和 RLCfg 解耦的核心原因是：环境任务和训练算法属于两个不同层面。

| 解耦好处             | 说明                                                         |
| -------------------- | ------------------------------------------------------------ |
| 任务和算法可独立修改 | 修改奖励或仿真参数时，不影响 PPO 超参数；修改学习率时，也不影响环境任务 |
| 便于实验复现         | 一个实验可以明确记录为 EnvCfg + RLCfg + seed                 |
| 便于算法对比         | 同一个环境可以接不同 RL 配置或训练后端                       |
| 便于任务迁移         | 同一个 PPO 配置思路可以迁移到不同环境                        |
| 便于问题排查         | 出现问题时可以判断是环境侧问题还是训练侧问题                 |

例如：

| 问题现象               | 优先检查                                             |
| ---------------------- | ---------------------------------------------------- |
| 机器人一开始抖动或飞走 | EnvCfg 中的模型、初始状态、sim_dt、ctrl_dt、动作尺度 |
| reward 上升但任务失败  | EnvCfg / Reward 中的奖励权重与奖励设计               |
| 训练曲线波动大         | RLCfg 中的 learning_rate、rollouts、mini_batches     |
| 训练速度慢             | RLCfg 中的 num_envs、网络结构、训练步数              |
| checkpoint 保存不合理  | RLCfg 中的 check_point_interval                      |

二者的关系

| 维度       | EnvCfg                    | RLCfg                                          |
| ---------- | ------------------------- | ---------------------------------------------- |
| 包         | motrix_envs               | motrix_rl                                      |
| 回答的问题 | 世界和任务是什么样的      | 用的什么算法 训练多久 多大的batch 网络 PPO超参 |
| 绑定键     | 环境名+仿真后端（比如NP） | 环境名+RL库+训练后端（JAX/torch）              |

1. ### 为什么用“配置类默认值 + 注册机制”管理实验

课程强调不要直接在训练脚本中写死参数，而应使用：

```Plain
配置类默认值 + 注册机制 + 必要时运行时覆盖
```

这样做的原因是：

| 方式           | 优点                                        |
| -------------- | ------------------------------------------- |
| 配置类默认值   | 提供稳定 baseline，不用每次手动输入全部参数 |
| dataclass 继承 | 子类只覆盖差异字段，减少重复代码            |
| 注册机制       | 通过环境名自动找到对应配置与实现            |
| 命令行覆盖     | 不改代码也能临时调整实验行为                |
| cfg_override   | 适合在实验脚本中动态覆盖少量参数            |

![img](https://tcnvbvs6dvhi.feishu.cn/space/api/box/stream/download/asynccode/?code=OTdjMzBmM2MwYmU3MzcyOTc1NDFjOGE5YTBhNmM3MmFfelRxU2hTZ0NsbXl6U0lxRDM0OERSZzV2bE5LWFFRbTNfVG9rZW46TFBXaGI5V3hwb3BGRTN4T2ZEN2N4QmdDbk9jXzE3ODM3NTg3MDE6MTc4Mzc2MjMwMV9WNA&add_watermark=true&scene_type=CCM)

![img](https://tcnvbvs6dvhi.feishu.cn/space/api/box/stream/download/asynccode/?code=YmE1NWFkZWI2YmM0YTEwOTgzNTc4MGY3NTMzNmEwMjBfbXdHcjhqeElzMUJFd3haVVhRT3FuZUNYcmNyMWliMGpfVG9rZW46TEhaYmJoSjNvb3BYR1R4RUQwcWM1MzJjbk5nXzE3ODM3NTg3MDE6MTc4Mzc2MjMwMV9WNA&add_watermark=true&scene_type=CCM)

训练脚本不应该成为“参数垃圾桶”，它应该主要负责：

```Plain
解析命令
→ 查找注册项
→ 加载配置
→ 创建环境和 Trainer
→ 启动训练
```

而不应该直接写大量环境参数和训练超参数。

## 06｜注册系统：新环境如何接入框架

1. ### 本节学习重点

本节主要学习 MotrixLab 中的注册系统。

MotrixLab 中有两套核心注册表：

| 注册表               | 所属模块 | 作用                                      |
| -------------------- | -------- | ----------------------------------------- |
| motrix_envs.registry | 环境侧   | 把环境名称绑定到 EnvCfg 和环境实现类      |
| motrix_rl.registry   | 训练侧   | 把环境名称和训练后端绑定到 RLCfg / PPOCfg |

本节最重要的理解是：

> 注册系统的作用是让框架通过一个字符串环境名，自动找到环境配置、环境实现和训练配置。

1. ### `motrix_envs.registry` 的作用

`motrix_envs.registry` 负责环境侧注册。

它主要绑定：

```Plain
环境名 name
→ EnvCfg 子类
→ Env / ABEnv / NpEnv 环境实现类
```

例如：

```Plain
"cartpole"
→ CartPoleEnvCfg
→ CartPoleEnv
```

它的统一入口通常是：

```Plain
make(name, sim_backend, env_cfg_override, num_envs)
```

也就是说，当训练脚本中指定：

```Bash
--env cartpole
```

框架可以通过环境注册表找到 CartPole 的配置类和环境实现类，再创建可运行的环境对象。

### 3. `motrix_rl.registry` 的作用

`motrix_rl.registry` 负责训练侧注册。

它主要绑定：

```Plain
环境名 env_name
+ RL 框架名
+ 训练后端 backend
→ RLCfg / PPOCfg 子类
```

例如：

```Plain
"cartpole" + "skrl" + "jax"
→ CartPolePPO
```

如果没有指定 backend，某些配置可以同时注册到 jax 和 torch。

这样做的意义是：

| 需求                          | 注册系统如何支持                        |
| ----------------------------- | --------------------------------------- |
| 同一个环境使用 JAX 后端训练   | 查找该环境名下 backend=jax 的 RL 配置   |
| 同一个环境使用 Torch 后端训练 | 查找该环境名下 backend=torch 的 RL 配置 |
| 同一个环境复用不同 PPO 超参   | 通过不同 RLCfg 子类管理                 |
| 新任务接入训练流程            | 注册环境配置、环境实现和 RL 配置        |

1. ### 三处名字必须一致

以 `cartpole` 为例，完整注册闭环中至少有三处名称必须一致：

| 位置         | 示例                            |
| ------------ | ------------------------------- |
| 环境配置注册 | @registry.envcfg("cartpole")    |
| 环境实现注册 | @registry.env("cartpole", "np") |
| RL 配置注册  | @rlcfg("cartpole")              |

三处字符串必须保持一致：

```Plain
"cartpole"
```

如果不一致，可能出现：

| 问题           | 原因                                       |
| -------------- | ------------------------------------------ |
| 环境名找不到   | CLI 中的 --env 与注册名不一致              |
| 环境实现找不到 | 只注册了 EnvCfg，没有注册 Env              |
| 训练配置找不到 | 环境注册了，但没有对应的 RLCfg             |
| 后端不匹配     | 注册的是 jax，运行时选择了 torch，或反过来 |

1. ### 为什么必须先注册 EnvCfg，再注册 Env

课程中强调，如果没有先注册 `@registry.envcfg`，就注册 `@registry.env`，会出错。

原因是：

```Plain
@envcfg 先创建环境名对应的元信息条目
@env 再把具体实现类挂到这个环境名下面
```

如果还没有 EnvCfg，注册表中就没有这个环境名对应的条目，那么 `@env` 不知道要把环境实现挂到哪里。

可以理解为：

```Plain
先建文件夹，再往里面放文件。
```

也就是：

```Plain
@envcfg("simple_walker")
→ 创建 simple_walker 的注册入口

@env("simple_walker", "np")
→ 把 simple_walker 的 np 环境实现挂进去
```

顺序错了，环境实现类就无法被正确登记。

1. ### 新环境接入 MotrixLab 的基本步骤

假设要接入一个新环境 `simple_walker`，可以按下面流程理解：

```Plain
1. 写 cfg.py
   定义 SimpleWalkerEnvCfg
   使用 @registry.envcfg("simple_walker") 注册环境配置

2. 写 simple_walker_np.py
   定义 SimpleWalkerEnv
   继承 NpEnv 或相关基类
   使用 @registry.env("simple_walker", "np") 注册环境实现

3. 修改 __init__.py
   确保 simple_walker_np.py 被 import
   让装饰器真正执行

4. 在 motrix_rl/cfgs.py 中写 RL 配置
   使用 @rlcfg("simple_walker") 注册 PPO 配置

5. 使用命令启动
   uv run scripts/train.py --env simple_walker
```

本节的关键点是：

> 装饰器只有在模块被 import 时才会执行。新环境不仅要写好代码，还要保证 import 链能触发注册。

1. ### 我的疑问总结

基本的流程和作用都清楚了，但还是有一些模糊的感觉，应该来源于python基础，对python语言的不熟悉

所以我需要迅速补充一下python的基础以及高级用法

## 07｜训练流程：从 train.py 到模型保存

1. ### 本节学习重点

本节主要学习从命令行启动训练到模型保存的完整过程。

典型训练命令为：

```Bash
uv run scripts/train.py --env cartpole
```

也可以加上参数，例如：

```Bash
uv run scripts/train.py --env cartpole --render --num-envs 1024
```

本节最重要的理解是：

> 训练流程不是 train.py 单独完成的，而是由 CLI 参数解析、注册表查询、配置加载、环境创建、SKRL 包装、PPO 训练、日志与 checkpoint 保存共同组成。

1. ### train.py 的作用

`train.py` 是启动层入口，主要负责解析命令行参数。

常见参数包括：

| 参数                 | 作用                            |
| -------------------- | ------------------------------- |
| --env                | 指定环境名，例如 cartpole       |
| --train-backend      | 指定训练后端，例如 jax 或 torch |
| --sim-backend        | 指定仿真后端                    |
| --num-envs           | 覆盖并行环境数量                |
| --seed / --rand-seed | 设置随机种子                    |
| --render             | 是否开启渲染                    |

train.py 不应该直接写训练算法细节，也不应该写环境任务逻辑。它主要负责把参数交给 Trainer 和注册系统。

1. ### 从 train.py 到 trainer.train() 的简化流程

训练流程可以概括为：

```Plain
用户输入命令
→ train.py 解析 CLI 参数
→ 根据 --env 获取环境名
→ 通过 motrix_rl.registry 查找默认 RLCfg
→ 根据命令行参数进行 cfg_override
→ 创建 Trainer
→ Trainer 调用 env_registry.make 创建环境
→ 设置随机种子
→ 使用 wrap_env 适配 SKRL 接口
→ 创建 policy / value model
→ 构造 PPO agent
→ 构造 SequentialTrainer
→ 调用 trainer.train()
→ 采样、更新、记录日志、保存 checkpoint
```

这个流程把第二周三讲内容串起来了：

| 阶段                     | 对应知识     |
| ------------------------ | ------------ |
| 查找 EnvCfg / RLCfg      | 配置系统     |
| 根据 env_name 找到实现类 | 注册系统     |
| 创建环境并开始训练       | 训练流程     |
| 保存模型和日志           | 训练结果管理 |

1. ### 环境创建流程

在 Trainer 内部，环境创建通常通过：

```Plain
env_registry.make(env_name, sim_backend, num_envs)
```

其流程可以理解为：

```Plain
查找 _envs 注册表
→ 实例化 env_cfg_cls()
→ 应用可选 env_cfg_override
→ 执行 validate()
→ 选择 sim_backend
→ 构造环境类
→ 返回可运行环境对象
```

这里体现了注册系统和配置系统的配合：

| 组件             | 作用               |
| ---------------- | ------------------ |
| 注册表           | 根据环境名找到类   |
| EnvCfg           | 提供环境默认参数   |
| env_cfg_override | 覆盖少量实验参数   |
| Env 实现类       | 创建真正可交互环境 |

1. ### PPO 训练执行流程

环境创建完成后，训练流程交给 SKRL PPO 体系执行。

简化理解为：

```Plain
并行运行 num_envs 个环境
→ 每个环境不断 step
→ 收集 rollouts 步经验
→ 写入 memory
→ 进行 learning_epochs 轮 mini-batch 更新
→ 计算 policy loss / value loss / entropy loss
→ 更新策略网络
→ 重复直到达到最大训练步数
```

在这个过程中：

| 数据             | 来源            |
| ---------------- | --------------- |
| observation      | Env 返回        |
| action           | Policy 输出     |
| reward           | Reward 计算     |
| done             | Env 判断        |
| metrics          | Env info 中提供 |
| checkpoint       | 按间隔保存      |
| TensorBoard 曲线 | 日志系统记录    |

1. ### 模型保存与日志记录

训练输出一般保存在：

```Plain
runs/{env_name}/
```

例如：

```Plain
runs/
└── cartpole/
    └── 时间戳_PPO/
        ├── checkpoints/
        │   ├── agent_500.pickle
        │   ├── agent_1000.pickle
        │   └── best_agent.pickle
        └── events.out.tfevents.*
```

其中：

| 文件或目录            | 作用                     |
| --------------------- | ------------------------ |
| checkpoints/          | 保存训练过程中的模型     |
| best_agent.*          | 保存表现最好的策略       |
| agent_{timestep}.*    | 保存不同训练步数的模型   |
| events.out.tfevents.* | TensorBoard 日志         |
| .pickle               | JAX 后端常见模型格式     |
| .pt                   | PyTorch 后端常见模型格式 |

TensorBoard 启动命令可以是：

```Bash
uv run tensorboard --logdir runs/cartpole
```

训练完成后，可以用 `play.py` 加载策略：

```Bash
uv run scripts/play.py --env cartpole
uv run scripts/play.py --env cartpole --policy runs/cartpole/.../checkpoints/best_agent.pickle
```

# 三、本周核心要点总结

1. ## 配置系统核心要点

| 要点     | 总结                                              |
| -------- | ------------------------------------------------- |
| EnvCfg   | 管环境、任务、仿真、奖励权重、控制参数            |
| RLCfg    | 管训练算法、网络结构、学习率、rollout、checkpoint |
| 解耦意义 | 环境和算法独立管理，便于复现、对比和排查          |
| 默认值   | 提供稳定 baseline                                 |
| 继承     | 子类只覆盖差异参数                                |
| override | 用于运行时临时调整少量参数                        |

1. ## 注册系统核心要点

| 要点       | 总结                                                         |
| ---------- | ------------------------------------------------------------ |
| 环境注册表 | motrix_envs.registry 负责 EnvCfg 和 Env                      |
| RL 注册表  | motrix_rl.registry 负责 RLCfg / PPOCfg                       |
| 环境名     | 是连接环境配置、环境实现和训练配置的关键字符串               |
| 注册顺序   | 先注册 EnvCfg，再注册 Env                                    |
| import 链  | 装饰器只有在模块被 import 时才会执行                         |
| 新环境接入 | 需要 [cfg.py](http://cfg.py)、环境实现、[__init__.py](http://__init__.py) import、RLCfg 注册共同完成 |

1. ## 训练流程核心要点

| 阶段     | 关键内容                                                  |
| -------- | --------------------------------------------------------- |
| 启动     | uv run scripts/[train.py](http://train.py) --env cartpole |
| 参数解析 | 解析 env、backend、num_envs、seed、render                 |
| 配置加载 | 通过 registry 获取默认 RLCfg，并应用 override             |
| 环境创建 | 通过 env_registry.make 创建环境                           |
| 包装环境 | 使用 wrapper 适配 SKRL 接口                               |
| 模型创建 | 创建 policy / value 网络                                  |
| PPO 训练 | rollout、mini-batch、loss、optimizer update               |
| 日志保存 | 写入 TensorBoard events                                   |
| 模型保存 | 保存 checkpoint 和 best_agent                             |

# 四、本周学习收获

通过第二周学习，我对 MotrixLab 的系统配置和训练运行机制有了更完整的理解。

第一周主要解决“MotrixLab 是什么、环境由什么组成、reward 为什么重要”等问题；第二周则进一步回答：

```Plain
这些配置如何被管理？
环境名如何找到对应代码？
train.py 运行后到底发生了什么？
训练结果保存在哪里？
```

本周最大的收获是：

> MotrixLab 的运行不是单个脚本逻辑，而是配置系统、注册系统和训练流程共同协作的结果。

现在我可以用下面的链路理解第二周的核心内容：

```Plain
EnvCfg / RLCfg 定义默认配置
        ↓
registry 把字符串环境名映射到配置和实现类
        ↓
train.py 解析命令行参数
        ↓
Trainer 加载 RL 配置并创建环境
        ↓
SKRL PPO 执行训练
        ↓
日志和 checkpoint 保存到 runs/{env_name}
```

# 五、当前不足与问题

| 问题                                                      | 当前理解                                                     | 后续计划                                            |
| --------------------------------------------------------- | ------------------------------------------------------------ | --------------------------------------------------- |
| 配置继承细节还不熟                                        | 已理解 dataclass 子类覆盖默认值，但还需要结合源码看具体字段  | 阅读 CartPolePPO 和 Go1Walk 配置类                  |
| 注册系统 import 链还需实践                                | 理解装饰器要被 import 才会执行，但还没有自己接入新任务       | 尝试写 simple_walker 的注册框架                     |
| [train.py](http://train.py) 到 Trainer 的调用还需跑通验证 | 已理解流程，但还没结合实际日志验证                           | 运行 CartPole 训练并查看 runs 目录                  |
| TensorBoard 曲线分析经验不足                              | 知道如何启动 TensorBoard，但还不熟悉各曲线含义               | 训练 CartPole 后记录 reward、loss、metrics 曲线     |
| checkpoint 加载流程还需实践                               | 理解 best_agent 优先加载，但还没实际使用 [play.py](http://play.py) 验证 | 训练后用 [play.py](http://play.py) 加载策略进行测试 |

# 六、下周学习计划

下周计划在本周“系统配置”的基础上，进入 Demo 分析和实际训练验证。

| 学习任务                                | 目标                                      | 预期产出                                           |
| --------------------------------------- | ----------------------------------------- | -------------------------------------------------- |
| 跑通 CartPole 默认训练                  | 熟悉 [train.py](http://train.py) 启动流程 | 训练命令和运行截图                                 |
| 查看 runs 目录                          | 理解日志和 checkpoint 保存结构            | 输出目录结构记录                                   |
| 启动 TensorBoard                        | 分析 reward、loss、metrics 曲线           | 曲线截图和简要分析                                 |
| 使用 [play.py](http://play.py) 加载模型 | 验证 best_agent 或指定 policy             | 测试命令和效果记录                                 |
| 拆解 CartPole 注册链                    | 找到 EnvCfg、Env、RLCfg 三处注册          | 注册链分析表                                       |
| 尝试 simple_walker 框架设计             | 理解新环境接入流程                        | [cfg.py](http://cfg.py)、env 类头部、import 链草稿 |

# 七、本周总结

第二周主要学习了 MotrixLab 的系统配置、注册机制和训练流程。通过 05、06、07 三讲，我理解了环境配置和训练配置如何分工，环境名如何通过注册系统连接配置类、环境实现类和训练配置类，以及一次训练任务如何从 `train.py` 启动并最终保存模型与日志。

本周最重要的三句话是：

1. **EnvCfg 管环境和任务，RLCfg 管算法和训练，二者解耦才能让实验清晰可控。**
2. **注册系统通过环境名把 EnvCfg、Env 和 RLCfg 串起来，新任务能否被识别，关键在于注册名一致和 import 链正确。**
3. **训练流程不是 train.py 单独完成的，而是配置解析、环境创建、SKRL 包装、PPO 更新、日志记录和 checkpoint 保存共同完成的。**

本周最终形成的理解是：

```Plain
配置系统决定“用什么参数”
注册系统决定“找到哪些类”
训练流程决定“如何运行起来”
日志和 checkpoint 决定“如何分析和复现结果”
```

后续学习中，我需要把这些概念落实到实际操作中，通过跑通 CartPole、查看 TensorBoard、加载 checkpoint 和分析注册链，进一步加深对 MotrixLab 工程流程的理解。