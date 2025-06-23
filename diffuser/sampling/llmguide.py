import torch
import numpy as np
from .guides import GuideWithNormalizer


# Adroit Env LLM Generated
class AdroitDoorLLMGuide(GuideWithNormalizer):
    def __init__(self):
        super().__init__()
        self.scaling_factors = {}
        self.dt = 1.
        self.dyn_model = None

    def forward(self, x, cond, t, dyn_model=None):
        self.dyn_model = dyn_model
        value = self.cal_value(x, dyn_model=dyn_model)
        return value

    def unnormalize(self, x, is_obs=True):
        norm_key = 'observations' if is_obs else 'actions'
        if self.normalizer is not None:
            obs_means = self.normalizer.normalizers[norm_key].means
            obs_stds = self.normalizer.normalizers[norm_key].stds
            obs_means = torch.from_numpy(obs_means).cuda()
            obs_stds = torch.from_numpy(obs_stds).cuda()
            obs = x * obs_stds + obs_means
        else:
            obs = x
        return obs

    def cal_dyn_reward(self, state, action):
        B, H, obs_dim = state.shape
        flat_obs = state[:, :-1, :].reshape(-1, state.shape[-1])
        flat_actions = action[:, :-1, :].reshape(-1, action.shape[-1])
        pred_next_states = self.dyn_model(
            state=flat_obs,
            action=flat_actions
        ).reshape((B, H - 1, obs_dim))

        actual_next_states = state[:, 1:, :]
        dyn_reward = torch.mean(
            torch.norm(actual_next_states - pred_next_states, p=2, dim=2), dim=1
        )

        return -dyn_reward

    def cal_value(self, x, without_normalizer=False, dyn_model=None):
        act_dim = 28

        normed_obs = x[:, :, act_dim:]
        normed_actions = x[:, :, :act_dim]
        value = self.guidance_fn(normed_obs, normed_actions, dyn_model=dyn_model, without_normalizer=without_normalizer)
        return value

    def guidance_fn(self, normed_obs, normed_actions, dyn_model=None, without_normalizer=False):
        import math
        """
        Guidance function for door opening task with the Adroit hand.
        Args:
            normed_obs: Normalized observations tensor of shape (B, H, obs_dim)
            normed_actions: Normalized actions tensor of shape (B, H, act_dim)
            dyn_model: Optional dynamics model for consistency checking
            without_normalizer: Boolean indicating if normalization should be skipped
        Returns:
            reward: Tensor of shape (B,) containing the guidance rewards
        """
        batch_size, horizon, _ = normed_obs.shape

        # Get the unnormalized observations if normalizer is provided
        obs = normed_obs if without_normalizer else self.unnormalize(normed_obs, is_obs=True)

        # Extract relevant state information
        palm_pos = obs[:, :, 30:33]  # Palm position
        handle_pos = obs[:, :, 33:36]  # Door handle position
        door_hinge_angle = obs[:, :, 28:29]  # Door hinge angle

        # Define target door angle (30 degrees = π/6 radians)
        target_door_angle = torch.full_like(door_hinge_angle, math.pi / 6)

        # Calculate grasp mask for phase transition
        # Use distance between palm and handle to determine if hand is close enough
        grasp_threshold = 0.1
        grasp_dist = torch.norm(palm_pos - handle_pos, p=2, dim=2)
        grasp_mask = (grasp_dist < grasp_threshold).float()

        # Phase 1: Pre-interaction rewards
        # Calculate reaching reward - guide hand to door handle
        reaching_dist = torch.norm(palm_pos - handle_pos, p=2, dim=2)
        reaching_reward = -torch.mean(reaching_dist, dim=1)  # Average over horizon

        # Scale reaching reward if not already scaled
        if 'reaching' not in self.scaling_factors:
            # Initialize scaling to make initial reward approximately 12
            with torch.no_grad():
                initial_reaching = -reaching_reward[0].item()
                self.scaling_factors['reaching'] = 12.0 / (initial_reaching + 1e-8)
        reaching_reward = reaching_reward * self.scaling_factors['reaching']

        # Phase 2: Post-interaction rewards
        # Calculate door angle reward
        door_angle_diff = torch.norm(door_hinge_angle - target_door_angle, p=2, dim=2)
        door_reward = -torch.mean(door_angle_diff, dim=1)  # Average over horizon

        # Scale door reward if not already scaled
        if 'door' not in self.scaling_factors:
            # Initialize scaling to make initial reward approximately 30
            with torch.no_grad():
                initial_door = -door_reward[0].item()
                self.scaling_factors['door'] = 30.0 / (initial_door + 1e-8)
        door_reward = door_reward * self.scaling_factors['door']

        # Calculate velocity constraint reward to ensure smooth door movement
        door_velocity = (door_hinge_angle[:, 1:, 0] - door_hinge_angle[:, :-1, 0]) / self.dt
        velocity_reward = -torch.norm(door_velocity, p=2, dim=1)

        # Scale velocity reward if not already scaled
        if 'velocity' not in self.scaling_factors:
            with torch.no_grad():
                initial_velocity = -velocity_reward[0].item()
                self.scaling_factors['velocity'] = 12.0 / (initial_velocity + 1e-8)
        velocity_reward = velocity_reward * self.scaling_factors['velocity']

        # Add dynamics consistency reward if model is provided
        dyn_reward = torch.zeros_like(reaching_reward)
        if dyn_model is not None:
            dyn_reward = self.cal_dyn_reward(state=normed_obs, action=normed_actions)
            # Scale dynamics reward if not already scaled
            if 'dynamics' not in self.scaling_factors:
                with torch.no_grad():
                    initial_dyn = dyn_reward[0].item()
                    self.scaling_factors['dynamics'] = 1.2 / (initial_dyn + 1e-8)
            dyn_reward = dyn_reward * self.scaling_factors['dynamics']

        # Combine rewards using the grasp mask
        # Pre-interaction phase: only reaching reward
        # Post-interaction phase: door reward + velocity reward + dynamics reward
        total_reward = (1 - grasp_mask[:, 0]) * reaching_reward + \
                       grasp_mask[:, 0] * (door_reward + velocity_reward + dyn_reward)

        return total_reward

    def metrics(self, x, **kwargs):
        # if x is numpy array, convert it to torch tensor
        if isinstance(x, np.ndarray): x = torch.from_numpy(x).cuda()
        with torch.no_grad():
            return {
                "door_hinge": self.cal_value(x, without_normalizer=True),
            }


class AdroitPenLLMGuide(GuideWithNormalizer):
    def __init__(self):
        super().__init__()
        self.scaling_factors = {}
        self.dt = 1.
        self.dyn_model = None

    def forward(self, x, cond, t, dyn_model=None):
        self.dyn_model = dyn_model
        value = self.cal_value(x, dyn_model=dyn_model, desired_pen=cond["desired_pen"])
        return value

    def unnormalize(self, x, is_obs=True):
        norm_key = 'observations' if is_obs else 'actions'
        if self.normalizer is not None:
            obs_means = self.normalizer.normalizers[norm_key].means
            obs_stds = self.normalizer.normalizers[norm_key].stds
            obs_means = torch.from_numpy(obs_means).cuda()
            obs_stds = torch.from_numpy(obs_stds).cuda()
            obs = x * obs_stds + obs_means
        else:
            obs = x
        return obs

    def cal_dyn_reward(self, state, action):
        B, H, obs_dim = state.shape
        flat_obs = state[:, :-1, :].reshape(-1, state.shape[-1])
        flat_actions = action[:, :-1, :].reshape(-1, action.shape[-1])
        pred_next_states = self.dyn_model(
            state=flat_obs,
            action=flat_actions
        ).reshape((B, H - 1, obs_dim))

        actual_next_states = state[:, 1:, :]
        dyn_reward = torch.mean(
            torch.norm(actual_next_states - pred_next_states, p=2, dim=2), dim=1
        )

        return -dyn_reward

    def cal_value(self, x, without_normalizer=False, dyn_model=None, desired_pen=None):
        act_dim = 24

        normed_obs = x[:, :, act_dim:]
        normed_actions = x[:, :, :act_dim]
        value = self.guidance_fn(normed_obs, normed_actions, dyn_model=dyn_model, without_normalizer=without_normalizer, desired_pen=desired_pen)
        return value

    def guidance_fn(self, normed_obs, normed_actions, dyn_model=None, without_normalizer=False, desired_pen=None):
        # Get batch size and horizon length
        batch_size, horizon, obs_dim = normed_obs.shape

        # Process target rotation
        target_rotation = desired_pen[..., -3:].reshape(batch_size, 1, 3).repeat(1, horizon, 1)

        # Initialize reward components
        reward = torch.zeros(batch_size, device=normed_obs.device)

        # Unnormalize observations if normalizer is provided
        if not without_normalizer:
            obs = self.unnormalize(normed_obs, is_obs=True)
        else:
            obs = normed_obs

        # Extract relevant states
        hand_joints = obs[..., :24]  # Hand joint positions
        pen_rotation = obs[..., 30:33]  # Pen rotation

        # 1. Orientation alignment reward using soft interpolation
        # Normalize vectors before computing similarity
        pen_rotation_norm = pen_rotation / (torch.norm(pen_rotation, p=2, dim=-1, keepdim=True) + 1e-6)
        target_rotation_norm = target_rotation / (torch.norm(target_rotation, p=2, dim=-1, keepdim=True) + 1e-6)

        # Compute similarity using dot product (higher means more aligned)
        orientation_similarity = torch.sum(pen_rotation_norm * target_rotation_norm, dim=-1)
        orientation_reward = torch.mean(orientation_similarity, dim=1)

        # Initialize scaling factor for orientation reward if not exists
        if 'orientation' not in self.scaling_factors:
            self.scaling_factors['orientation'] = 1.0 / (orientation_reward[0].abs().item() + 1e-6)

        reward = reward + self.scaling_factors['orientation'] * orientation_reward

        # 2. Hand joint movement smoothness reward
        # Calculate joint position differences between consecutive timesteps
        joint_diffs = hand_joints[:, 1:] - hand_joints[:, :-1]
        smoothness_penalty = torch.norm(joint_diffs, p=2, dim=-1)  # Shape: (batch_size, horizon-1)
        smoothness_reward = -torch.mean(smoothness_penalty, dim=1)  # Average over horizon

        # Initialize scaling factor for smoothness reward if not exists
        if 'smoothness' not in self.scaling_factors:
            self.scaling_factors['smoothness'] = 1.0 / (smoothness_reward[0].abs().item() + 1e-6)

        reward = reward + self.scaling_factors['smoothness'] * smoothness_reward

        # 3. Dynamic consistency reward (if model provided)
        if dyn_model is not None:
            dyn_reward = self.cal_dyn_reward(state=normed_obs, action=normed_actions)

            # Initialize scaling factor for dynamics reward if not exists
            if 'dynamics' not in self.scaling_factors:
                self.scaling_factors['dynamics'] = 2.0 / (dyn_reward[0].abs().item() + 1e-6)

            reward = reward + self.scaling_factors['dynamics'] * dyn_reward

        return reward

    def metrics(self, x, **kwargs):
        # if x is numpy array, convert it to torch tensor
        if isinstance(x, np.ndarray): x = torch.from_numpy(x).cuda()
        with torch.no_grad():
            return {
                "pen_pos": self.cal_value(x, without_normalizer=True),
            }


class AdroitHammerLLMGuide(GuideWithNormalizer):
    def __init__(self):
        super().__init__()
        self.scaling_factors = {}
        self.dt = 1.
        self.dyn_model = None

    def forward(self, x, cond, t, dyn_model=None):
        self.dyn_model = dyn_model
        value = self.cal_value(x, dyn_model=dyn_model, tool_pos=cond["tool_pos"])
        return value

    def unnormalize(self, x, is_obs=True):
        norm_key = 'observations' if is_obs else 'actions'
        if self.normalizer is not None:
            obs_means = self.normalizer.normalizers[norm_key].means
            obs_stds = self.normalizer.normalizers[norm_key].stds
            obs_means = torch.from_numpy(obs_means).cuda()
            obs_stds = torch.from_numpy(obs_stds).cuda()
            obs = x * obs_stds + obs_means
        else:
            obs = x
        return obs

    def cal_dyn_reward(self, state, action):
        B, H, obs_dim = state.shape
        flat_obs = state[:, :-1, :].reshape(-1, state.shape[-1])
        flat_actions = action[:, :-1, :].reshape(-1, action.shape[-1])
        pred_next_states = self.dyn_model(
            state=flat_obs,
            action=flat_actions
        ).reshape((B, H - 1, obs_dim))

        actual_next_states = state[:, 1:, :]
        dyn_reward = torch.mean(
            torch.norm(actual_next_states - pred_next_states, p=2, dim=2), dim=1
        )

        return -dyn_reward

    def cal_value(self, x, without_normalizer=False, dyn_model=None, **kwargs):
        act_dim = 26

        normed_obs = x[:, :, act_dim:]
        normed_actions = x[:, :, :act_dim]
        value = self.guidance_fn(normed_obs, normed_actions, dyn_model=dyn_model,
                                 without_normalizer=without_normalizer, **kwargs)
        return value

    def guidance_fn(self, normed_obs, normed_actions, dyn_model=None, without_normalizer=False, tool_pos=None, **kwargs):
        """
        Guidance function for hammer-nail task with Adroit hand.
        Args:
            normed_obs: Normalized observations, shape (B, H, obs_dim)
            normed_actions: Normalized actions, shape (B, H, act_dim)
            dyn_model: Optional dynamics model for consistency checking
            without_normalizer: Boolean indicating if normalization should be skipped
        Returns:
            reward: Total reward tensor of shape (B,)
        """
        batch_size = normed_obs.shape[0]
        horizon_len = normed_obs.shape[1]
        device = normed_obs.device

        # Get unnormalized observations if normalizer is provided
        obs = normed_obs if without_normalizer else self.unnormalize(normed_obs, is_obs=True)

        # Extract relevant observations across all timesteps
        palm_pos = obs[:, :, 33:36]  # Hand palm position
        hammer_pos = obs[:, :, 36:39]  # Hammer position
        nail_pos = obs[:, :, 42:45]  # Nail position
        nail_insertion = obs[:, :, 26]  # Nail insertion depth, keep dim for proper broadcasting
        tool_pos = tool_pos[:, None, :].repeat(1, horizon_len, 1)

        # Calculate grasp mask based on distance between palm and hammer
        # Use first timestep to determine if hand has grasped hammer
        grasp_threshold = 0.1
        grasp_mask = torch.norm(palm_pos[:, 0, :] - hammer_pos[:, 0, :], p=2, dim=1) < grasp_threshold

        # Initialize total reward
        total_reward = torch.zeros(batch_size, device=device)

        # Phase 1: Pre-interaction guidance (hand approaching hammer)
        pre_grasp_reward = -torch.mean(
            torch.norm(palm_pos - hammer_pos, p=2, dim=2),
            dim=1
        )

        # Adaptive scaling for pre-grasp reward
        if 'pre_grasp' not in self.scaling_factors:
            self.scaling_factors['pre_grasp'] = 6.0 / (torch.abs(pre_grasp_reward[0]) + 1e-6)

        total_reward = total_reward + self.scaling_factors['pre_grasp'] * pre_grasp_reward

        # Phase 2: Post-interaction guidance (hammer control and nail insertion)
        # Only apply if hand has grasped hammer
        if torch.any(grasp_mask):
            contact_mask = torch.norm(tool_pos - nail_pos, p=2, dim=2) < 0.1
            # Target nail insertion (halfway = 0.04m)
            target_insertion = 0.04 * torch.ones_like(nail_insertion)
            insertion_reward = \
                -torch.norm(nail_insertion - target_insertion, p=2, dim=1) #* contact_mask[:, 0]

            # Adaptive scaling for insertion reward
            if 'insertion' not in self.scaling_factors:
                self.scaling_factors['insertion'] = 6.0 / (torch.abs(insertion_reward[0]) + 1e-6)

            # Constraint on hammer position changes (smooth movement)
            hammer_joint_pos_changes = torch.norm(
                obs[:, 1:, 27:33] - obs[:, :-1, 27:33],
                p=2, dim=2
            )
            hammer_joint_reward = -torch.mean(hammer_joint_pos_changes, dim=1)

            # Adaptive scaling for nail movement constraint
            if 'hammer_joint' not in self.scaling_factors:
                self.scaling_factors['hammer_joint'] = 6.0 / (torch.abs(hammer_joint_reward[0]) + 1e-6)

            # Constraint on hammer position changes (smooth movement)
            hammer_pos_changes = torch.norm(
                hammer_pos[:, 1:, :] - hammer_pos[:, :-1, :],
                p=2, dim=2
            )
            hammer_movement_reward = -torch.mean(hammer_pos_changes, dim=1)

            # Adaptive scaling for hammer movement constraint
            if 'hammer_movement' not in self.scaling_factors:
                self.scaling_factors['hammer_movement'] = 12.0 / (torch.abs(hammer_movement_reward[0]) + 1e-6)  # 100.

            # Add dynamics consistency reward if model provided
            if dyn_model is not None:
                dyn_reward = -self.cal_dyn_reward(state=normed_obs, action=normed_actions)

                # Adaptive scaling for dynamics reward
                if 'dynamics' not in self.scaling_factors:
                    self.scaling_factors['dynamics'] = 0.3 / (torch.abs(dyn_reward[0]) + 1e-6)

                # Apply dynamics reward only to grasped trajectories
                total_reward = total_reward + self.scaling_factors['dynamics'] * dyn_reward * grasp_mask.float()

            # Add all Phase 2 rewards
            phase2_reward = (self.scaling_factors['insertion'] * insertion_reward +
                            self.scaling_factors['hammer_joint'] * hammer_joint_reward +
                             self.scaling_factors['hammer_movement'] * hammer_movement_reward)

            # Apply Phase 2 rewards only to grasped trajectories
            total_reward = total_reward + phase2_reward * grasp_mask.float()

        return total_reward

    def metrics(self, x, **kwargs):
        # if x is numpy array, convert it to torch tensor
        if isinstance(x, np.ndarray): x = torch.from_numpy(x).cuda()
        with torch.no_grad():
            return {
                "diff_goal": self.cal_value(x, without_normalizer=True, goal_pos=kwargs["goal_pos"]),
            }