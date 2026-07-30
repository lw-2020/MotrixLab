# 视频素材状态

作业要求的实验视频位置已预留，但当前没有 Franka Lift Cube 历史 checkpoint，且 CUDA 不可用，无法完成修改前后正式训练和录像。

恢复训练后应补充：

- `franka_lift_cube_baseline.mp4`：原始奖励 100k 步 checkpoint。
- `franka_lift_cube_progress_reward.mp4`：进度奖励 150k 步 checkpoint。

两段视频应使用相同 seed、相同初始状态、单环境和确定性均值动作录制。仓库自带的 `docs/source/_static/videos/franka_lift_cube.mp4` 仅为官方示例，不作为本次对照实验视频。
