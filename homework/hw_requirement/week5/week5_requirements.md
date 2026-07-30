## 机械臂与抓取demo

### 学习重点

- 机械臂控制任务的核心难点
- 抓取、到达、操作类任务的奖励设计
- 接触控制与精细动作学习

### 课程作业

1. 结合课程内容，修改 MotrixLab 源代码中 franka-lift-cube 任务奖励函数，并尝试增大训练步数，实现更优抓取效果。
2. 自行研究 Franka 打开抽屉任务，整理强化学习 8 个要素，并和 franka-lift-cube 做对比分析。

### 交付要求

**franka-lift-cube 奖励函数修改前后对比视频、franka-lift-cube 和打开抽屉任务的强化学习要素对比文档。**



### 学习参考链接

1. 重点学习文档：https://github.com/Xbotics-Embodied-AI-club/Motphys-Xbotics-Robot-Rl-Sim-Training-Camp/blob/main/docs/%E5%BC%BA%E5%8C%96%E5%AD%A6%E4%B9%A0%E4%B8%8EMotrixLab%E5%85%A5%E9%97%A8/%E7%BA%BF%E4%B8%8A%E8%A7%86%E9%A2%91%E6%95%99%E6%A1%88/10-%E6%9C%BA%E6%A2%B0%E8%87%82%E4%B8%8E%E6%8A%93%E5%8F%96Demo%E8%AE%B2%E8%A7%A3.md
2. 视频：https://www.bilibili.com/video/BV1F2V26vExQ?vd_source=91634cbf64601de85242fe9c84399bc9&spm_id_from=333.788.videopod.sections
3. motrixlab官方仓库指南：https://motrixlab.readthedocs.io/zh-cn/latest/user_guide/demo/franka_lift_cube.html

总仓库：https://github.com/Motphys/MotrixLab/blob/main/README.zh-CN.md

本周相关demo示例

奖励函数修改参考：增加了进度百分比奖励，更改了奖励权重

![image-20260724195510146](/home/liuwei/.config/Typora/typora-user-images/image-20260724195510146.png)

![image-20260724195525615](/home/liuwei/.config/Typora/typora-user-images/image-20260724195525615.png)

### 结果曲线相关链接以及训练的注意事项

1. 测试训练结果：uv run scripts/play.py --env {env-name}

2. 使用tensorboard来截取对应的结果曲线：uv run tensorboard --logdir runs/{env-name}
3. 使用torch后端进行训练
4. 如果无法录制视频，而周报中有视频要求，空出视频位置留待后续补充

