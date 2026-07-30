# 图片素材状态

当前没有可用的 Franka Lift Cube 历史 TensorBoard event，且 2026-07-24 检查时 CUDA 驱动不可用，因此未生成或伪造训练曲线。

恢复训练后应补充：

- `franka_lift_cube_training_comparison.png`：A/B/C 三组平均瞬时 reward、平均 episode return。
- `franka_lift_cube_task_metrics.png`：抬升率、目标成功率、方块到目标距离。
- `franka_lift_cube_reward_terms.png`：修改版各奖励分项曲线。

曲线必须从对应 run 的 TensorBoard event 提取，并在图注中标明 run 目录。
