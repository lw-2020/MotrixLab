## 基础Demo：倒立摆cartpole/单摆pendulum/双连杆acrobot

### 学习重点

- 经典控制任务的特点
- 小规模状态空间与动作空间分析
- 基础强化学习训练流程示例

### 课程作业

1. 跑通三个基础控制 Demo，整理三个任务强化学习 8 个要素的相同点和不同点。
2. 修改 MotrixLab 源代码中单摆任务奖励函数的能量部分，对比修改前后单摆最后竖直的效果。
3. 自行探索双关节机械臂控制任务，整理强化学习 8 个要素。

### 交付要求

**三个经典任务跑通视频、单摆奖励函数修改前后对比视频、三个 Demo 对比文档和双关节机械臂控制任务分析文档。**



### 学习参考链接

1. 重点学习文档：https://github.com/Xbotics-Embodied-AI-club/Motphys-Xbotics-Robot-Rl-Sim-Training-Camp/blob/main/docs/%E5%BC%BA%E5%8C%96%E5%AD%A6%E4%B9%A0%E4%B8%8EMotrixLab%E5%85%A5%E9%97%A8/%E7%BA%BF%E4%B8%8A%E8%A7%86%E9%A2%91%E6%95%99%E6%A1%88/06-%E5%9F%BA%E7%A1%80%E6%8E%A7%E5%88%B6Demo%E8%AE%B2%E8%A7%A3-%E5%80%92%E7%AB%8B%E6%91%86%E5%8D%95%E6%91%86%E5%8F%8C%E8%BF%9E%E6%9D%86.md
2. 视频：https://www.bilibili.com/video/BV1hKVm6DE5q/
3. motrixlab官方仓库指南：

总仓库：https://github.com/Motphys/MotrixLab/blob/main/README.zh-CN.md

本周相关demo示例

https://motrixlab.readthedocs.io/zh-cn/latest/user_guide/demo/cartpole.html	

https://motrixlab.readthedocs.io/zh-cn/latest/user_guide/demo/pendulum.html

https://motrixlab.readthedocs.io/zh-cn/latest/user_guide/demo/acrobot.html

### 结果曲线相关链接以及训练的注意事项

1. 测试训练结果：uv run scripts/play.py --env pendulum

2. 使用tensorboard来截取对应的结果曲线：uv run tensorboard --logdir runs/{env-name}
3. 使用torch后端进行训练
4. 如果无法录制视频，而周报中有视频要求，空出视频位置留待后续补充

