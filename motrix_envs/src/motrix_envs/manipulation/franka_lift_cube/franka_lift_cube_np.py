# Copyright (C) 2020-2025 Motphys Technology Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

import gymnasium as gym
import motrixsim as mtx
import numpy as np

from motrix_envs import registry
from motrix_envs.np.env import NpEnv, NpEnvState

from .cfg import FrankaLiftCubeEnvCfg


@registry.env("franka-lift-cube", "np")
class FrankaLiftCubeEnv(NpEnv):
    _cfg: FrankaLiftCubeEnvCfg

    def __init__(self, cfg: FrankaLiftCubeEnvCfg, num_envs: int = 1):
        super().__init__(cfg, num_envs=num_envs)
        self.default_joint_pos = self._cfg.init_state.default_joint_pos

        self._action_dim = 8
        self._obs_dim = 36  # 9 + 9 + 3 + 7 + 8
        self._action_space = gym.spaces.Box(-1.0, 1.0, (self._action_dim,), dtype=np.float32)
        self._observation_space = gym.spaces.Box(-np.inf, np.inf, (self._obs_dim,), dtype=np.float32)

        self._num_dof_pos = 9  # self._model.num_dof_pos # 9
        self._num_dof_vel = 9  # self._model.num_dof_vel # 9
        self._init_dof_pos = self.default_joint_pos
        self._init_dof_vel = np.zeros(self._num_dof_vel, dtype=np.float32)

        self._cube = self._model.get_geom("cube")
        self._body = self._model.get_body("link0")

        self.hand = self._model.get_site("gripper")
        self._left_finger_pad = self._model.get_geom("left_finger_pad")
        self._right_finger_pad = self._model.get_geom("right_finger_pad")

        self.joint_pos_min_limit = self._cfg.control_config.min_pos
        self.joint_pos_max_limit = self._cfg.control_config.max_pos

        self._state_for_render = None

        self.count = 0

    @property
    def observation_space(self):
        return self._observation_space

    @property
    def action_space(self):
        return self._action_space

    def apply_action(self, actions: np.ndarray, state: NpEnvState):
        assert actions.shape == (state.data.shape[0], self._action_dim), actions.shape
        assert np.isfinite(actions).all(), "actions must be finite"

        # Keep the policy interface normalized.  Without this scale an initial
        # PPO action can change every arm joint by roughly one radian per step.
        actions = np.clip(actions, -1.0, 1.0)
        state.info["last_actions"] = state.info["current_actions"]
        state.info["current_actions"] = actions

        old_joint_pos = self.get_dof_pos(state.data)[:, : self._action_dim - 1]
        new_joint_pos = actions[:, : self._action_dim - 1] * self._cfg.control_config.arm_action_scale + old_joint_pos

        # Positive final action closes the gripper.  This must be deterministic:
        # the former Bernoulli sample could open a well-grasped cube on any step.
        gripper_open_pos = self._cfg.control_config.gripper_open_pos
        gripper_target = 0.5 * gripper_open_pos * (1.0 - actions[:, -1])
        state.info["current_gripper_action"] = gripper_target.astype(np.float32)

        new_pos = np.concatenate([new_joint_pos, gripper_target[:, None]], axis=-1)

        # step action
        cliped_new_pos = np.clip(
            new_pos, self.joint_pos_min_limit, self.joint_pos_max_limit, dtype=np.float32
        )  # clip new pos to limit

        state.data.actuator_ctrls = cliped_new_pos

        return state

    def update_state(self, state: NpEnvState):
        self._state_for_render = state
        # compute observation
        obs = self._compute_observation(state.data, state.info)

        # compute truncated
        truncated = self._check_termination(state)

        # compute reward
        reward = self._compute_reward(state, truncated)

        state.obs = obs
        state.reward = reward
        state.terminated = truncated  # np.logical_or(truncated, done)

        self.count += 1

        return state

    def reset(self, data: mtx.SceneData):
        num_reset = data.shape[0]

        # Robot arm initial joint angle noise
        noise_pos = np.zeros((num_reset, self._num_dof_pos), dtype=np.float32)
        noise_pos[:, :7] = np.random.uniform(
            -self._cfg.init_state.joint_pos_reset_noise_scale,
            self._cfg.init_state.joint_pos_reset_noise_scale,
            (num_reset, 7),
        )
        robot_dof_pos = self._init_dof_pos + noise_pos
        robot_dof_pos[:, :7] = np.clip(
            robot_dof_pos[:, :7], self.joint_pos_min_limit[:7], self.joint_pos_max_limit[:7]
        )

        # Domain randomization for cube position
        # x -0.1, 0.1
        # y -0.25, 0.25
        x_low, x_high = -0.1, 0.1
        y_low, y_high = -0.25, 0.25
        pos_x = np.random.uniform(x_low, x_high, num_reset)
        pos_y = np.random.uniform(y_low, y_high, num_reset)
        cube_dof_pos = np.column_stack(
            [
                pos_x,
                pos_y,
                np.full(num_reset, 0.021),
                np.ones(num_reset),
                np.zeros((num_reset, 3)),
            ]
        ).astype(np.float32)
        scene_dof_pos = np.concatenate([robot_dof_pos, cube_dof_pos], axis=-1)

        scene_dof_vel = np.concatenate([self._init_dof_vel, np.zeros(6, dtype=np.float32)])
        scene_dof_vel = np.tile(scene_dof_vel, (num_reset, 1))

        # Reset
        data.reset(self._model)
        data.set_dof_vel(scene_dof_vel)
        data.set_dof_pos(scene_dof_pos, self._model)
        self._model.forward_kinematic(data)

        commands = self._generated_commands(num_reset)
        cube_pos = self._cube.get_pose(data)[:, :3]
        left_pad_pos = self._left_finger_pad.get_pose(data)[:, :3]
        right_pad_pos = self._right_finger_pad.get_pose(data)[:, :3]
        pinch_center = 0.5 * (left_pad_pos + right_pad_pos)
        initial_pinch_distance = np.linalg.norm(cube_pos - pinch_center, axis=-1)
        command_cube_max_length = np.maximum(
            np.linalg.norm(cube_pos - commands, axis=-1),
            np.finfo(np.float32).eps,
        )

        info = {
            "current_actions": np.zeros((num_reset, self._action_dim), dtype=np.float32),
            "last_actions": np.zeros((num_reset, self._action_dim), dtype=np.float32),
            "commands": commands,
            "command_cube_max_length": command_cube_max_length.astype(np.float32),
            "initial_cube_height": cube_pos[:, 2].astype(np.float32),
            "prev_pinch_distance": initial_pinch_distance.astype(np.float32),
            "prev_lift_height": np.zeros(num_reset, dtype=np.float32),
            "prev_goal_distance": command_cube_max_length.astype(np.float32),
            "current_gripper_action": np.full(
                num_reset, self._cfg.control_config.gripper_open_pos, dtype=np.float32
            ),
            "Reward": {},
            "metrics": {},
        }

        # Check for nan
        assert not np.isnan(info["commands"]).any(), "commands contain nan"

        obs = self._compute_observation(data, info)
        return obs, info

    def _compute_observation(self, data: mtx.SceneData, info: dict):
        dof_pos = self.get_dof_pos(data)  # shape: # not necessarily (self.num_envs, 9)
        dof_vel = self.get_dof_vel(data)  # shape: # not necessarily (num_envs, 9)
        dof_pos_rel = self._get_joint_pos_rel(dof_pos)
        dof_vel_rel = self._get_joint_vel_rel(dof_vel)

        object_pick_pose = self._cube.get_pose(data)

        object_lift_pos = info["commands"]

        last_actions = info["current_actions"]

        obs = np.concatenate([dof_pos_rel, dof_vel_rel, object_pick_pose, object_lift_pos, last_actions], axis=-1)

        assert obs.shape == (data.shape[0], self._obs_dim)
        assert not np.isnan(obs).any(), "obs contain nan"
        return obs.astype(np.float32)

    def _check_termination(self, state: NpEnvState):
        cube_height = self._cube.get_pose(state.data)[:, 2]
        truncated = cube_height < -0.05  # New truncated condition

        # Check joint velocity is not too large (set to 5 radians per second here)
        joint_vel = self.get_dof_vel(state.data)
        truncated = np.logical_or(truncated, np.abs(joint_vel).max(axis=-1) > 10)

        # Check cube velocity
        cube_vel = self._cube.get_linear_velocity(state.data)  # shape = (*data.shape, 3).
        truncated = np.logical_or(truncated, np.abs(cube_vel).max(axis=-1) > 10)
        return truncated

    def _compute_reward(self, state: NpEnvState, truncated: np.ndarray):
        cube_pos = self._cube.get_pose(state.data)[:, :3]
        object_command_dist = np.linalg.norm(cube_pos - state.info["commands"], axis=-1)

        # The cube must enter the volume between the two fingers; TCP distance
        # alone also rewards poses above or beside the object.
        gripper_open_pos = self._cfg.control_config.gripper_open_pos
        finger_pos = self.get_dof_pos(state.data)[:, 7]
        close_amount = np.clip(1.0 - finger_pos / gripper_open_pos, 0.0, 1.0)
        left_pad_pos = self._left_finger_pad.get_pose(state.data)[:, :3]
        right_pad_pos = self._right_finger_pad.get_pose(state.data)[:, :3]
        pinch_center = 0.5 * (left_pad_pos + right_pad_pos)
        pinch_distance = np.linalg.norm(cube_pos - pinch_center, axis=-1)
        # The initial TCP-to-cube distance is roughly 0.3 m, so this must be
        # broader than the final pinch-alignment tolerance to be learnable.
        pinch_proximity = 1.0 - np.tanh(pinch_distance / 0.20)
        pinch_alignment = 1.0 - np.tanh(pinch_distance / 0.025)
        grasp_quality = close_amount * pinch_alignment

        # Measure height relative to the actual reset pose.  The MJCF cube has
        # a local offset, so a fixed world-height reference is incorrect.
        lift_height = np.clip(cube_pos[:, 2] - state.info["initial_cube_height"], 0.0, 0.18)
        lift_progress = lift_height / 0.18
        lifted = lift_height > 0.04
        stable_hold = grasp_quality > 0.40

        # Progress terms break the "hover next to the cube" local optimum.
        # They are clipped, bounded, and therefore cannot dominate the task.
        prev_pinch_distance = state.info.get("prev_pinch_distance", pinch_distance)
        prev_lift_height = state.info.get("prev_lift_height", np.zeros_like(lift_height))
        prev_goal_distance = state.info.get("prev_goal_distance", object_command_dist)
        approach_progress = np.clip((prev_pinch_distance - pinch_distance) / 0.03, -1.0, 1.0)
        lift_progress_delta = np.clip((lift_height - prev_lift_height) / 0.02, -1.0, 1.0)
        goal_progress = np.clip((prev_goal_distance - object_command_dist) / 0.03, -1.0, 1.0)

        goal_proximity = 1.0 - np.tanh(object_command_dist / 0.10)
        transport_progress = np.clip(
            1.0 - object_command_dist / state.info["command_cube_max_length"], 0.0, 1.0
        )
        success = (object_command_dist < 0.05) & (lift_height > 0.10) & stable_hold

        action_diff_sq = np.sum(np.square(state.info["current_actions"] - state.info["last_actions"]), axis=-1)
        joint_vel_sq = np.sum(np.square(self.get_dof_vel(state.data)[:, : self._num_dof_vel]), axis=1)

        reward_terms = {
            # Reach with an open hand, then close only once the cube is inside
            # the pinch region.  This avoids rewarding premature closure.
            "approach": 0.75 * pinch_proximity * (1.0 - close_amount),
            "approach_progress": 0.50 * approach_progress * (1.0 - close_amount),
            "grasp": 2.50 * grasp_quality,
            # A small ungated lift term permits discovery by contact; the bulk
            # of the height reward requires an aligned, closed gripper.
            "lift": 8.00 * lift_progress * (0.20 + 0.80 * grasp_quality),
            "lift_progress": 1.50 * lift_progress_delta * (0.20 + 0.80 * grasp_quality),
            "transport": 4.00 * transport_progress * lifted * stable_hold,
            "goal_progress": 1.00 * goal_progress * lifted * stable_hold,
            "goal_proximity": 2.00 * goal_proximity * lifted * stable_hold,
            "success": 12.0 * success.astype(np.float32),
            "action_penalty": -1e-3 * action_diff_sq,
            "joint_velocity_penalty": -1e-4 * joint_vel_sq,
            "truncation_penalty": -2.0 * truncated,
        }
        reward = np.sum(np.stack(list(reward_terms.values()), axis=0), axis=0).astype(np.float32)

        state.info["Reward"] = {**reward_terms, "total": reward}
        state.info["metrics"] = {
            "pinch_distance_m": pinch_distance,
            "cube_target_distance_m": object_command_dist,
            "cube_lift_height_m": lift_height,
            "lifted_fraction": lifted.astype(np.float32),
            "pinch_alignment": pinch_alignment,
            "grasp_quality": grasp_quality,
            "transport_progress": transport_progress,
            "target_success_fraction": success.astype(np.float32),
        }

        state.info["prev_pinch_distance"] = pinch_distance.astype(np.float32)
        state.info["prev_lift_height"] = lift_height.astype(np.float32)
        state.info["prev_goal_distance"] = object_command_dist.astype(np.float32)

        return reward

    def get_dof_pos(self, data: mtx.SceneModel):
        return self._body.get_joint_dof_pos(data)

    def get_dof_vel(self, data: mtx.SceneModel):
        return self._body.get_joint_dof_vel(data)

    def _get_joint_pos_rel(self, dof_pos: np.ndarray):
        return dof_pos - self.default_joint_pos

    def _get_joint_vel_rel(self, dof_vel: np.ndarray):
        return dof_vel - self._init_dof_vel

    def _generated_commands(self, num_envs: int):
        # Command is the final object_pose that cube should reach
        x_low, x_high = self._cfg.command_config.target_pos_x
        y_low, y_high = self._cfg.command_config.target_pos_y
        z_low, z_high = self._cfg.command_config.target_pos_z

        pos_x = np.random.uniform(x_low, x_high, num_envs)
        pos_y = np.random.uniform(y_low, y_high, num_envs)
        pos_z = np.random.uniform(z_low, z_high, num_envs)
        command_cube_target_pos = np.stack([pos_x, pos_y, pos_z], axis=-1)

        assert not np.isnan(command_cube_target_pos).any(), "command_cube_target_pos contain nan"
        return command_cube_target_pos
