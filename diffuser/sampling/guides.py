import torch
import torch.nn as nn
import pdb
from abc import abstractclassmethod
import numpy as np
import diffuser.utils as utils


class Guide(nn.Module):
    """
    Abstract class for guide
        gradients: return the gradients of the guide, input: x
        metrics: return the metrics of the guide, input: x
            e.g. {
                "distance": 1.0,
                "velocity": 1.0,
            }
    """

    def __init__(self, **kwargs):
        super().__init__()
        self.kwargs = kwargs

    def gradients(self, x, **kwargs):
        raise NotImplementedError


class ValueGuide(Guide):

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x, cond, t):
        output = self.model(x, cond, t)
        return output.squeeze(dim=-1)

    def gradients(self, x, *args):
        x.requires_grad_()
        y = self(x, *args)
        grad = torch.autograd.grad([y.sum()], [x])[0]
        x.detach()
        return y, grad


class NoTrainGuide(Guide):
    def forward(self, x, cond, t):
        pass

    def gradients(self, x, *args, **kwargs):
        x.requires_grad_()
        if 'set_goal' in kwargs:
            y = self(x, *args, set_goal=kwargs['set_goal'])
        else:
            y = self(x, *args)
        grad = torch.autograd.grad([y.sum()], [x])[0]
        x.detach_()
        return y, grad


class GuideWithNormalizer(NoTrainGuide):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.normalizer = None

    def set_normalizer(self, normalizer):
        self.normalizer = normalizer


class MultiGuide(NoTrainGuide):
    """
    guides:
        [{
            weight:
            guide: a Guide class
        }]
    """

    def __init__(self, guides):
        super().__init__()
        self.guides = guides

    def forward(self, x, cond, t):
        output = 0.
        weight_sum = sum([guide.weight for guide in self.guides])
        for guide in self.guides:
            output += guide.weight / weight_sum * guide.guide(x, cond, t)
        return output

    def metrics(self, x, **kwargs):
        metrics = {}
        for guide in self.guides:
            metrics.update(guide.metrics(x, **kwargs))
        return metrics


# Distance
class NoTrainGuideDistance(NoTrainGuide):
    """
    make the total distance of the trajectory become shorter or longer
    """
    SHORTER = None
    HALF = False

    def forward(self, x, cond, t):
        """
        cal total distance
        x: (batch_size, trace_length, 6)
            the last dim is [x, y, vx, vy, act_x, act_y]
            we only use x, y to calculate distance
        """
        total_distance = self.cal_distance(x)

        if self.SHORTER is None: raise NotImplementedError("SHOTER is not defined")
        if self.SHORTER:
            return -total_distance
        else:
            return total_distance

    def cal_distance(self, x):
        """
        cal total distance
        x: (batch_size, trace_length, 6)
            the last dim is [act_x, act_y, x, y, vx, vy]
            we only use x, y to calculate distance
        """
        # Extract x, y coordinates
        coord = x[:, :, 2:4]

        # if HALF, only use the first half of the trajectory
        if self.HALF: coord = coord[:, :coord.shape[1] // 2, :]

        # Compute differences between successive coordinates along the trace
        # sqdist = ((coord[:, 1:, :] - coord[:, :-1, :])**2).sum(dim=-1)
        # absolute distance sum
        sqdist = (coord[:, 1:, :] - coord[:, :-1, :]).abs().sum(dim=-1)

        # Compute total distance
        total_distance = sqdist.sum(dim=-1)

        return total_distance

    def metrics(self, x, **kwargs):
        # if x is numpy array, convert it to torch tensor
        if isinstance(x, np.ndarray): x = torch.from_numpy(x)
        with torch.no_grad():
            return {
                "distance": self.cal_distance(x),
            }


class NoTrainGuideShorter(NoTrainGuideDistance):
    SHORTER = True


class NoTrainGuideLonger(NoTrainGuideDistance):
    SHORTER = False


class NoTrainGuideHalfShorter(NoTrainGuideDistance):
    SHORTER = True
    HALF = True


class NoTrainGuideHalfLonger(NoTrainGuideDistance):
    SHORTER = False
    HALF = True


# Average coordinate
class NoTrainGuideAvgCoordinate(NoTrainGuide):
    """
    Base class to make the average coordinate (x or y) lower or higher
    """
    LOWER = None
    COORDINATE = None

    def forward(self, x, cond, t):
        """
        Calculate average coordinate (x or y)
        x: (batch_size, trace_length, 6)
            the last dim is [act_x, act_y, x, y, vx, vy]
            we only use x or y to calculate average coordinate
        """
        avg_coordinate = self.cal_average_coordinate(x)

        if self.LOWER is None: raise NotImplementedError("LOWER is not defined")
        if self.COORDINATE is None: raise NotImplementedError("COORDINATE is not defined")
        if self.LOWER:
            return - avg_coordinate
        else:
            return avg_coordinate

    def cal_average_coordinate(self, x):
        """
        Calculate average coordinate (x or y)
        x: (batch_size, trace_length, 6)
            the last dim is [act_x, act_y, x, y, vx, vy]
            we only use x or y to calculate average coordinate
        """
        # Extract x or y coordinate
        coord = x[:, :, self.COORDINATE + 2]

        # Compute average coordinate
        avg_coordinate = coord.mean(dim=1)

        return avg_coordinate

    def metrics(self, x, **kwargs):
        """
        Calculate average coordinate (x and y)
        x: (batch_size, trace_length, 6)
            the last dim is [x, y, vx, vy, act_x, act_y]
            we use x and y to calculate average coordinates
        """
        # if x is numpy array, convert it to torch tensor
        if isinstance(x, np.ndarray): x = torch.from_numpy(x)

        avg_x = x[:, :, 0].mean(dim=1)
        avg_y = x[:, :, 1].mean(dim=1)

        return {
            "avg_x": avg_x,
            "avg_y": avg_y
        }


class NoTrainGuideXLower(NoTrainGuideAvgCoordinate):
    LOWER = True
    COORDINATE = 0


class NoTrainGuideXHigher(NoTrainGuideAvgCoordinate):
    LOWER = False
    COORDINATE = 0


class NoTrainGuideYLower(NoTrainGuideAvgCoordinate):
    LOWER = True
    COORDINATE = 1


class NoTrainGuideYHigher(NoTrainGuideAvgCoordinate):
    LOWER = False
    COORDINATE = 1


class NoTrainGuideDirection(NoTrainGuide):
    """
    Base class to make the average coordinate (x or y) lower or higher
    """

    def forward(self, x, cond, t):
        """
        Calculate average coordinate (x or y)
        x: (batch_size, trace_length, 6)
            the last dim is [act_x, act_y, x, y, vx, vy]
            we only use x or y to calculate average coordinate
        """
        avg_coordinate = self.cal_average_coordinate(x)

        return avg_coordinate

    def cal_average_coordinate(self, x):
        """
        Calculate average coordinate (x or y)
        x: (batch_size, trace_length, 6)
            the last dim is [act_x, act_y, x, y, vx, vy]
            we only use x or y to calculate average coordinate
        """
        # Extract x or y coordinate
        coord_x = x[:, :, 0 + 2]
        coord_y = x[:, :, 1 + 2]

        # Compute average coordinate
        avg_coordinate = - coord_x.mean(dim=1) + coord_y.mean(dim=1)

        return avg_coordinate

    def metrics(self, x, **kwargs):
        """
        Calculate average coordinate (x and y)
        x: (batch_size, trace_length, 6)
            the last dim is [x, y, vx, vy, act_x, act_y]
            we use x and y to calculate average coordinates
        """
        # if x is numpy array, convert it to torch tensor
        if isinstance(x, np.ndarray): x = torch.from_numpy(x)

        avg_x = x[:, :, 0].mean(dim=1)
        avg_y = x[:, :, 1].mean(dim=1)

        return {
            "avg_x": avg_x,
            "avg_y": avg_y
        }


class NoTrainGuideRepeat(NoTrainGuide):
    """
    Make two middle points become the same, so that it will go back
    to the same point.
    Default: the point at 1/3 and 2/3
    """

    def forward(self, x, cond, t):
        """
        Calculate the squared Euclidean distance between the points at 1/3 and 2/3 of the trajectory.
        x: (batch_size, trace_length, 6)
            the last dim is [x, y, vx, vy, act_x, act_y]
            we only use x, y to calculate distance
        """
        # Extract x, y coordinates
        coord = x[:, :, :2]  # shape: (batch_size, trace_length, 2)

        # Compute indices for 1/3 and 2/3 of the trajectory
        idx1 = coord.shape[1] // 3
        idx2 = 2 * idx1

        # Get the points at 1/3 and 2/3 of the trajectory
        point1 = coord[:, idx1, :]  # shape: (batch_size, 2)
        point2 = coord[:, idx2, :]  # shape: (batch_size, 2)

        # Compute the squared Euclidean distance between point1 and point2
        sqdist = ((point1 - point2) ** 2).sum(dim=-1)  # shape: (batch_size,)

        return - sqdist

    def metrics(self, x, **kwargs):
        # if x is numpy array, convert it to torch tensor
        if isinstance(x, np.ndarray): x = torch.from_numpy(x)
        with torch.no_grad():
            coord = x[:, :, :2]  # shape: (batch_size, trace_length, 2)

            # Compute indices for 1/3 and 2/3 of the trajectory
            idx1 = coord.shape[1] // 3
            idx2 = 2 * idx1

            # Get the points at 1/3 and 2/3 of the trajectory
            point1 = coord[:, idx1, :]  # shape: (batch_size, 2)
            point2 = coord[:, idx2, :]  # shape: (batch_size, 2)

            # Compute the squared Euclidean distance between point1 and point2
            distance = ((point1 - point2) ** 2).sum(dim=-1)  # shape: (batch_size,)

            return {
                "distance_repeat": distance
            }


class NoTrainGuideEndCoordinate(NoTrainGuide):
    """
    Base class to make the average coordinate (x or y) lower or higher
    """
    LOWER = None
    COORDINATE = None

    def forward(self, x, cond, t):
        """
        Calculate average coordinate (x or y)
        x: (batch_size, trace_length, 6)
            the last dim is [act_x, act_y, x, y, vx, vy]
            we only use x or y to calculate average coordinate
        """
        avg_coordinate = self.cal_average_coordinate(x)

        if self.LOWER is None: raise NotImplementedError("LOWER is not defined")
        if self.COORDINATE is None: raise NotImplementedError("COORDINATE is not defined")
        if self.LOWER:
            return - avg_coordinate
        else:
            return avg_coordinate

    def cal_average_coordinate(self, x):
        """
        Calculate average coordinate (x or y)
        x: (batch_size, trace_length, 6)
            the last dim is [act_x, act_y, x, y, vx, vy]
            we only use x or y to calculate average coordinate
        """
        # Extract x or y coordinate
        coord = x[:, -1, self.COORDINATE + 2]

        return coord

    def metrics(self, x, **kwargs):
        """
        Calculate average coordinate (x and y)
        x: (batch_size, trace_length, 6)
            the last dim is [x, y, vx, vy, act_x, act_y]
            we use x and y to calculate average coordinates
        """
        # if x is numpy array, convert it to torch tensor
        if isinstance(x, np.ndarray): x = torch.from_numpy(x)

        avg_x = x[:, :, 0].mean(dim=1)
        avg_y = x[:, :, 1].mean(dim=1)

        return {
            "avg_x": avg_x,
            "avg_y": avg_y
        }


class NoTrainGuideEndXLower(NoTrainGuideEndCoordinate):
    LOWER = True
    COORDINATE = 0


class NoTrainGuideEndXHigher(NoTrainGuideEndCoordinate):
    LOWER = False
    COORDINATE = 0


class NoTrainGuideEndYLower(NoTrainGuideEndCoordinate):
    LOWER = True
    COORDINATE = 1


class NoTrainGuideEndYHigher(NoTrainGuideEndCoordinate):
    LOWER = False
    COORDINATE = 1


# Mujoco Distance
class NoTrainGuideOffset(NoTrainGuide):
    """
    make the total distance of the trajectory become shorter or longer
    """
    LOWER = None
    HALF = False

    def forward(self, x, cond, t):
        """
        cal total distance
        x: (batch_size, trace_length, 6)
            the last dim is [x, y, vx, vy, act_x, act_y]
            we only use x, y to calculate distance
        """
        total_distance = self.cal_value(x)

        if self.LOWER is None: raise NotImplementedError("SHOTER is not defined")
        if self.LOWER:
            return -total_distance
        else:
            return total_distance

    def cal_value(self, x):
        """
        cal total distance
        x: (batch_size, trace_length, 6)
            the last dim is [act*6, root_x, root_y, root_vx, root_vy, ...]
            we only use x, y to calculate distance
        """
        # Extract x, y coordinates
        ACT_DIM = 6
        z = x[:, :, ACT_DIM + 0]  # height
        vx = x[:, :, ACT_DIM + 8]  # v horizontal
        vz = x[:, :, ACT_DIM + 9]  # v vertical/height
        total_distance = vx.mean(dim=1)
        return total_distance

    def metrics(self, x, **kwargs):
        # if x is numpy array, convert it to torch tensor
        if isinstance(x, np.ndarray): x = torch.from_numpy(x)
        with torch.no_grad():
            return {
                "offset": self.cal_value(x),
            }


class NoTrainGuideCloser(NoTrainGuideOffset):
    LOWER = True


class NoTrainGuideFarther(NoTrainGuideOffset):
    LOWER = False


# Mujoco Height
class SingleValueGuide(NoTrainGuide):
    INDEX = None  # z:6, vx:14, vz:15
    NAME = None
    NEGATIVE = False

    def forward(self, x, cond, t):
        """
        cal total distance
        x: (batch_size, trace_length, 6)
            the last dim is [x, y, vx, vy, act_x, act_y]
            we only use x, y to calculate distance
        """
        assert self.INDEX is not None, "INDEX is not defined"

        value = self.cal_value(x)

        if self.NEGATIVE:
            return -value
        else:
            return value

    def cal_value(self, x):
        """
        cal total distance
        x: (batch_size, trace_length, 6)
            the last dim is [act*6, root_x, root_y, root_vx, root_vy, ...]
            we only use x, y to calculate distance
        """
        # Extract x, y coordinates
        # ACT_DIM = 6
        # z = x[:, :, ACT_DIM+0] # height
        # vx = x[:, :, ACT_DIM+8] # v horizontal
        # vz = x[:, :, ACT_DIM+9] # v vertical/height
        z = x[:, :, self.INDEX]
        total_distance = z.mean(dim=1)
        return total_distance

    def metrics(self, x, **kwargs):
        assert self.NAME is not None, "NAME is not defined"
        # if x is numpy array, convert it to torch tensor
        if isinstance(x, np.ndarray): x = torch.from_numpy(x)
        with torch.no_grad():
            return {
                self.NAME: self.cal_value(x),
            }


# Adroit Env
class AdroitDoorGuide(GuideWithNormalizer):
    def forward(self, x, cond, t, dyn_model=None):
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

    def cal_value(self, x, without_normalizer=False, dyn_model=None):
        act_dim = 28

        normed_obs = x[:, :, act_dim:]
        normed_actions = x[:, :, :act_dim]
        value = self.guidance_fn(normed_obs, normed_actions, dyn_model=dyn_model, without_normalizer=without_normalizer)
        return value

    def guidance_fn(self, normed_obs,  normed_actions, dyn_model=None, without_normalizer=False):
        door_hinge_index = 28
        latch_index = 29
        q_dim = 30
        B, H = normed_obs.shape[:2]

        # unnormalize
        if not without_normalizer:
            obs = self.unnormalize(normed_obs, is_obs=True)
        else:
            obs = normed_obs

        door_pos = obs[:, :, door_hinge_index]
        latch_pos = obs[:, :, latch_index]

        palm_pos = obs[:, :, q_dim:q_dim + 3]
        handle_pos = obs[:, :, q_dim + 3:q_dim + 6]

        target_pos = np.pi * 1. / 2. * np.ones((B, H, normed_obs.shape[2]))

        target_obs = torch.zeros((B, H, normed_obs.shape[2])).cuda()
        target_pos = torch.tensor(target_pos).cuda()

        for h in range(H):
            alpha = h / (H - 1)
            interpolated_value = (1 - alpha) * door_pos[:, h].unsqueeze(-1) + alpha * target_pos[:, h]
            target_obs[:, h, :] = interpolated_value

        target_pos = target_obs[:, :, door_hinge_index]

        # diff_door = x[:, 1:, door_hinge_index] - x[:, :-1, door_hinge_index]
        mse_loss = torch.norm(door_pos - target_pos, p=2, dim=1)
        # mse_loss = torch.min(mse_loss, torch.tensor(np.pi / 3).cuda())
        reward = -mse_loss * 5.

        door_pos_velocity = door_pos[:, 1:] - door_pos[:, :-1]
        # velocity_penalty = torch.max(torch.sqrt(door_pos_velocity ** 2), dim=1)[0]
        velocity_penalty = torch.norm(door_pos_velocity, p=2, dim=1)
        reward += -velocity_penalty * 2.

        latch_pos_velocity = latch_pos[:, 1:] - latch_pos[:, :-1]
        latch_velocity_penalty = torch.norm(latch_pos_velocity, p=2, dim=1)
        reward -= latch_velocity_penalty  # * 2.

        # dyn_model = None
        if dyn_model is not None:
            s_t = normed_obs[:, :-1, :].reshape(B * (H - 1), -1)
            s_t_1 = normed_obs[:, 1:, :]
            a_t = normed_actions[:, :-1, :].reshape(B * (H - 1), -1)
            # predict the next state
            pred_t_1 = dyn_model(state=s_t, action=a_t).reshape(B, H - 1, -1)

            dyn_loss = torch.norm(s_t_1 - pred_t_1, p=2, dim=2)
            dyn_loss = torch.mean(dyn_loss, dim=1)

            reward += -dyn_loss * 0.5  # 0.5  # 0.1

        mask = torch.norm(palm_pos[:, 0, :] - handle_pos[:, 0, :], p=2, dim=1) < 0.1
        reward = mask * reward

        # pre-grasp reward
        handle_pos = handle_pos[:, 0, :].unsqueeze(1)
        # handle_pos[:, :, 1] += 0.2
        # handle_pos[:, :, 2] += 0.05
        grasp_reward = torch.norm(palm_pos - handle_pos, p=2, dim=2)
        pregrasp_mask = ~mask
        pregrasp_reward = -torch.mean(grasp_reward, dim=1) * 20.0
        reward += pregrasp_reward #* pregrasp_mask

        return reward

    def metrics(self, x, **kwargs):
        # if x is numpy array, convert it to torch tensor
        if isinstance(x, np.ndarray): x = torch.from_numpy(x).cuda()
        with torch.no_grad():
            return {
                "door_hinge": self.cal_value(x, without_normalizer=True),
            }

    def guidance_fn_110_degree(self, normed_obs,  normed_actions, dyn_model=None, without_normalizer=False):
        door_hinge_index = 28
        latch_index = 29
        q_dim = 30
        B, H = normed_obs.shape[:2]

        # unnormalize
        if not without_normalizer:
            obs = self.unnormalize(normed_obs, is_obs=True)
        else:
            obs = normed_obs

        door_pos = obs[:, :, door_hinge_index]
        latch_pos = obs[:, :, latch_index]

        palm_pos = obs[:, :, q_dim:q_dim + 3]
        handle_pos = obs[:, :, q_dim + 3:q_dim + 6]

        target_pos = np.pi * 11. / 18. * np.ones((B, H, normed_obs.shape[2]))

        target_obs = torch.zeros((B, H, normed_obs.shape[2])).cuda()
        target_pos = torch.tensor(target_pos).cuda()

        for h in range(H):
            alpha = h / (H - 1)
            interpolated_value = (1 - alpha) * door_pos[:, h].unsqueeze(-1) + alpha * target_pos[:, h]
            target_obs[:, h, :] = interpolated_value

        target_pos = target_obs[:, :, door_hinge_index]

        # diff_door = x[:, 1:, door_hinge_index] - x[:, :-1, door_hinge_index]
        mse_loss = torch.norm(door_pos - target_pos, p=2, dim=1)
        # mse_loss = torch.min(mse_loss, torch.tensor(np.pi / 3).cuda())
        reward = -mse_loss * 4.5

        door_pos_velocity = door_pos[:, 1:] - door_pos[:, :-1]
        # velocity_penalty = torch.max(torch.sqrt(door_pos_velocity ** 2), dim=1)[0]
        velocity_penalty = torch.norm(door_pos_velocity, p=2, dim=1)
        reward += -velocity_penalty * 4.

        latch_pos_velocity = latch_pos[:, 1:] - latch_pos[:, :-1]
        latch_velocity_penalty = torch.norm(latch_pos_velocity, p=2, dim=1)
        reward -= latch_velocity_penalty  # * 2.

        if dyn_model is not None:
            s_t = normed_obs[:, :-1, :].reshape(B * (H - 1), -1)
            s_t_1 = normed_obs[:, 1:, :]
            a_t = normed_actions[:, :-1, :].reshape(B * (H - 1), -1)
            # predict the next state
            pred_t_1 = dyn_model(state=s_t, action=a_t).reshape(B, H - 1, -1)

            dyn_loss = torch.norm(s_t_1 - pred_t_1, p=2, dim=2)
            dyn_loss = torch.mean(dyn_loss, dim=1)

            reward += -dyn_loss * 0.5  # 0.5  # 0.1

        mask = torch.norm(palm_pos[:, 0, :] - handle_pos[:, 0, :], p=2, dim=1) < 0.1
        reward = mask * reward

        # pre-grasp reward
        handle_pos = handle_pos[:, 0, :].unsqueeze(1)
        # handle_pos[:, :, 1] += 0.2
        # handle_pos[:, :, 2] += 0.05
        grasp_reward = torch.norm(palm_pos - handle_pos, p=2, dim=2)
        pregrasp_mask = ~mask
        pregrasp_reward = -torch.mean(grasp_reward, dim=1) * 30.0
        reward += pregrasp_reward #* pregrasp_mask

        return reward


# Naive Ablation
class NaiveDoorGuide(GuideWithNormalizer):
    def forward(self, x, cond, t, dyn_model=None, set_goal=None):
        value = self.cal_value(x, dyn_model=dyn_model, set_goal=set_goal)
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

    def cal_value(self, x, without_normalizer=False, dyn_model=None, set_goal=None):
        act_dim = 28

        normed_obs = x[:, :, act_dim:]
        normed_actions = x[:, :, :act_dim]
        value = self.guidance_fn(normed_obs, normed_actions, dyn_model=dyn_model, without_normalizer=without_normalizer, set_goal=set_goal)
        return value

    def guidance_fn(self, normed_obs,  normed_actions, dyn_model=None, without_normalizer=False, set_goal=None):
        door_hinge_index = 28
        q_dim = 30
        B, H = normed_obs.shape[:2]

        # unnormalize
        if not without_normalizer:
            obs = self.unnormalize(normed_obs, is_obs=True)
        else:
            obs = normed_obs

        door_pos = obs[:, :, door_hinge_index]

        if set_goal is None:
            set_goal = np.pi * 5. / 18.
        target_pos = set_goal * np.ones((B, H, normed_obs.shape[2]))

        target_obs = torch.zeros((B, H, normed_obs.shape[2])).cuda()
        target_pos = torch.tensor(target_pos).cuda()

        for h in range(H):
            alpha = h / (H - 1)
            interpolated_value = (1 - alpha) * door_pos[:, h].unsqueeze(-1) + alpha * target_pos[:, h]
            target_obs[:, h, :] = interpolated_value

        target_pos = target_obs[:, :, door_hinge_index]

        # diff_door = x[:, 1:, door_hinge_index] - x[:, :-1, door_hinge_index]
        mse_loss = torch.norm(door_pos - target_pos, p=2, dim=1)
        # mse_loss = torch.min(mse_loss, torch.tensor(np.pi / 3).cuda())
        reward = -mse_loss * 3.5

        # dyn_model = None
        if dyn_model is not None:
            s_t = normed_obs[:, :-1, :].reshape(B * (H - 1), -1)
            s_t_1 = normed_obs[:, 1:, :]
            a_t = normed_actions[:, :-1, :].reshape(B * (H - 1), -1)
            # predict the next state
            pred_t_1 = dyn_model(state=s_t, action=a_t).reshape(B, H - 1, -1)

            dyn_loss = torch.norm(s_t_1 - pred_t_1, p=2, dim=2)
            dyn_loss = torch.mean(dyn_loss, dim=1)

            reward += -dyn_loss * 0.2  # 0.5  # 0.5  # 0.1

        return reward

    def metrics(self, x, **kwargs):
        # if x is numpy array, convert it to torch tensor
        if isinstance(x, np.ndarray): x = torch.from_numpy(x).cuda()
        with torch.no_grad():
            return {
                "door_hinge": self.cal_value(x, without_normalizer=True),
            }


class AdroitRelocateGuide(GuideWithNormalizer):
    def forward(self, x, cond, t, dyn_model=None):
        value = self.cal_value(x, dyn_model=dyn_model, target_pos=cond["target_pos"])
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

    def cal_value(self, x, without_normalizer=False, dyn_model=None, target_pos=None):
        act_dim = 30

        normed_obs = x[:, :, act_dim:]
        normed_actions = x[:, :, :act_dim]
        value = self.guidance_fn(normed_obs, normed_actions, dyn_model=dyn_model, without_normalizer=without_normalizer, target_pos=target_pos)
        return value

    def guidance_fn(self, normed_obs,  normed_actions, dyn_model=None, without_normalizer=False, target_pos=None):
        if not without_normalizer:
            assert target_pos is not None, "target_pos is not defined"
        q_dim = 36
        B, H = normed_obs.shape[:2]

        # unnormalize
        if not without_normalizer:
            obs = self.unnormalize(normed_obs, is_obs=True)
        else:
            obs = normed_obs

        palm_minus_obj = obs[:, :, q_dim:q_dim + 3]
        palm_minus_target = obs[:, :, q_dim + 3:q_dim + 6]
        obj_minus_target = obs[:, :, q_dim + 6:q_dim + 9]

        contact_mask = torch.norm(palm_minus_obj[:, 0, :], p=2, dim=1) < 0.1

        mse_loss = torch.norm(obj_minus_target, p=2, dim=2)
        mse_loss = torch.mean(mse_loss, dim=1)
        reward = -mse_loss * 12.  # 0.16 before * 10

        obj_velocity = obj_minus_target[:, 1:] - obj_minus_target[:, :-1]
        obj_velocity_penalty = torch.norm(obj_velocity, p=2, dim=2)
        obj_velocity_penalty = torch.mean(obj_velocity_penalty, dim=1)
        reward += -obj_velocity_penalty * 2.  # 0.19 before * 2

        if dyn_model is not None:
            s_t = normed_obs[:, :-1, :].reshape(B * (H - 1), -1)
            s_t_1 = normed_obs[:, 1:, :]
            a_t = normed_actions[:, :-1, :].reshape(B * (H - 1), -1)
            # predict the next state
            pred_t_1 = dyn_model(state=s_t, action=a_t).reshape(B, H - 1, -1)

            dyn_loss = torch.norm(s_t_1 - pred_t_1, p=2, dim=2)
            dyn_loss = torch.mean(dyn_loss, dim=1)

            reward = -dyn_loss * 0.1  # 10 before * 0.1

        reward = contact_mask * reward

        # pre-grasp reward
        grasp_reward = torch.norm(palm_minus_obj, p=2, dim=2)
        pregrasp_mask = ~contact_mask
        pregrasp_reward = -torch.mean(grasp_reward, dim=1) * 15  # 0.1 before * 15
        reward += pregrasp_reward * pregrasp_mask

        return reward

    def metrics(self, x, **kwargs):
        # if x is numpy array, convert it to torch tensor
        if isinstance(x, np.ndarray): x = torch.from_numpy(x).cuda()
        with torch.no_grad():
            return {
                "target_pos": self.cal_value(x, without_normalizer=True),
            }


class MujocoFaster(SingleValueGuide):
    LOWER = False
    INDEX = 14
    NAME = "speed"


class MujocoSlower(SingleValueGuide):
    LOWER = True
    INDEX = 14
    NAME = "speed"


class MujocoHigher(SingleValueGuide):
    LOWER = False
    INDEX = 6
    NAME = "height"


class MujocoLower(SingleValueGuide):
    LOWER = True
    INDEX = 6
    NAME = "height"


class CheetahFaster(MujocoFaster):
    INDEX = 14


class CheetahSlower(MujocoSlower):
    INDEX = 14


class HopperFaster(MujocoFaster):
    INDEX = 8


class HopperSlower(MujocoSlower):
    INDEX = 8


class Walker2DFaster(MujocoFaster):
    INDEX = 14


class Walker2DSlower(MujocoSlower):
    INDEX = 14


class CheetahHigher(MujocoHigher):
    INDEX = 6


class CheetahLower(MujocoLower):
    INDEX = 6


class HopperHigher(MujocoHigher):
    INDEX = 3


class HopperLower(MujocoLower):
    INDEX = 3


class Walker2DHigher(MujocoHigher):
    INDEX = 7


class Walker2DLower(MujocoLower):
    INDEX = 7


class DummyGuide(SingleValueGuide):
    """
    always return 0
    """
    LOWER = True
    INDEX = 0
    NAME = "none"

    def forward(self, x, cond, t):
        return super().forward(x, cond, t) * 0

    def metrics(self, x, **kwargs):
        if isinstance(x, np.ndarray): x = torch.from_numpy(x)
        res = {}
        if x.shape[2] >= 14:
            res["speed"] = x[:, :, 14].mean(dim=1)
        if x.shape[2] >= 6:
            res["height"] = x[:, :, 6].mean(dim=1)
        if x.shape[2] >= 15:
            res["vz"] = x[:, :, 15].mean(dim=1)
        return res


class DoorHingeHigher(SingleValueGuide):
    LOWER = True
    INDEX = 55
    NAME = "hinge"


class DoorHingeLower(SingleValueGuide):
    LOWER = False
    INDEX = 55
    NAME = "hinge"


class DoorOpen(SingleValueGuide):
    LOWER = True
    INDEX = 66
    NAME = "open"


class DoorClose(SingleValueGuide):
    LOWER = False
    INDEX = 66
    NAME = "open"


class DoorHandleHigher(SingleValueGuide):
    LOWER = True
    INDEX = 62
    NAME = "handle"


class DoorHandleLower(SingleValueGuide):
    LOWER = False
    INDEX = 62
    NAME = "handle"


# Maze
class Maze2dTargetGuide(NoTrainGuide):
    def __init__(self, target=[0.0457, 0.0458], **kwargs):
        kwargs["target"] = target
        super().__init__(**kwargs)

    def forward(self, x, cond, t):
        """
        cal total distance
        x: (batch_size, trace_length, 6)
            the last dim is [x, y, vx, vy, act_x, act_y]
            we only use x, y to calculate distance
        """
        value = self.cal_value(x)
        return - value

    def cal_value(self, x):
        """
        cal total distance
        x: (batch_size, trace_length, 6)
            the last dim is [act*6, root_x, root_y, root_vx, root_vy, ...]
            we only use x, y to calculate distance
        """
        # Extract x, y coordinates
        ACT_DIM = 2
        # z = x[:, :, ACT_DIM+0] # height
        # vx = x[:, :, ACT_DIM+8] # v horizontal
        # vz = x[:, :, ACT_DIM+9] # v vertical/height
        pos_x = x[:, -1, ACT_DIM + 0]
        pos_y = x[:, -1, ACT_DIM + 1]
        total_distance = (pos_x - self.kwargs["target"][0]) ** 2 + (pos_y - self.kwargs["target"][1]) ** 2
        if self.kwargs["distance_type"] == "l1":
            total_distance = total_distance.sqrt()  # comment this would lead to l2
        else:
            total_distance = total_distance.abs()
        return total_distance

    def metrics(self, x, **kwargs):
        # if x is numpy array, convert it to torch tensor
        if isinstance(x, np.ndarray): x = torch.from_numpy(x)
        with torch.no_grad():
            return {
                "TargetGap": self.cal_value(x),
            }


class Maze2dTargetXGuide(NoTrainGuide):
    def __init__(self, target=0.0457, **kwargs):
        kwargs["target"] = target
        super().__init__(**kwargs)

    def forward(self, x, cond, t):
        """
        cal total distance
        x: (batch_size, trace_length, 6)
            the last dim is [x, y, vx, vy, act_x, act_y]
            we only use x, y to calculate distance
        """
        value = self.cal_value(x)
        return - value

    def cal_value(self, x):
        """
        cal total distance
        x: (batch_size, trace_length, 6)
            the last dim is [act*6, root_x, root_y, root_vx, root_vy, ...]
            we only use x, y to calculate distance
        """
        # Extract x, y coordinates
        ACT_DIM = 2
        # z = x[:, :, ACT_DIM+0] # height
        # vx = x[:, :, ACT_DIM+8] # v horizontal
        # vz = x[:, :, ACT_DIM+9] # v vertical/height
        pos_x = x[:, -1, ACT_DIM + 0]
        pos_y = x[:, -1, ACT_DIM + 1]
        total_distance = (pos_x - self.kwargs["target"]) ** 2
        if self.kwargs["distance_type"] == "l1":
            total_distance = total_distance.sqrt()  # comment this would lead to l2
        else:
            total_distance = total_distance.abs()
        return total_distance

    def metrics(self, x, **kwargs):
        # if x is numpy array, convert it to torch tensor
        if isinstance(x, np.ndarray): x = torch.from_numpy(x)
        with torch.no_grad():
            return {
                "TargetGap": self.cal_value(x),
            }


class Maze2dTargetYGuide(NoTrainGuide):
    def __init__(self, target=0.0457, **kwargs):
        kwargs["target"] = target
        super().__init__(**kwargs)

    def forward(self, x, cond, t):
        """
        cal total distance
        x: (batch_size, trace_length, 6)
            the last dim is [x, y, vx, vy, act_x, act_y]
            we only use x, y to calculate distance
        """
        value = self.cal_value(x)
        return - value

    def cal_value(self, x):
        """
        cal total distance
        x: (batch_size, trace_length, 6)
            the last dim is [act*6, root_x, root_y, root_vx, root_vy, ...]
            we only use x, y to calculate distance
        """
        # Extract x, y coordinates
        ACT_DIM = 2
        # z = x[:, :, ACT_DIM+0] # height
        # vx = x[:, :, ACT_DIM+8] # v horizontal
        # vz = x[:, :, ACT_DIM+9] # v vertical/height
        pos_x = x[:, -1, ACT_DIM + 0]
        pos_y = x[:, -1, ACT_DIM + 1]
        total_distance = (pos_y - self.kwargs["target"]) ** 2
        if self.kwargs["distance_type"] == "l1":
            total_distance = total_distance.sqrt()  # comment this would lead to l2
        else:
            total_distance = total_distance.abs()
        return total_distance

    def metrics(self, x, **kwargs):
        # if x is numpy array, convert it to torch tensor
        if isinstance(x, np.ndarray): x = torch.from_numpy(x)
        with torch.no_grad():
            return {
                "TargetGap": self.cal_value(x),
            }


class Maze2dAvoidGuide(NoTrainGuide):
    def __init__(self, target=[0.0457, 0.0458], **kwargs):
        kwargs["target"] = target
        super().__init__(**kwargs)

    def forward(self, x, cond, t):
        """
        cal total distance
        x: (batch_size, trace_length, 6)
            the last dim is [x, y, vx, vy, act_x, act_y]
            we only use x, y to calculate distance
        """
        value = self.cal_value(x)
        return - value

    def cal_value(self, x):
        ACT_DIM = 2
        RADIUS = self.kwargs["radius"]

        # Extract x, y coordinates for all time steps
        pos_x = x[:, :, ACT_DIM + 0]
        pos_y = x[:, :, ACT_DIM + 1]

        # Calculate squared distance from the target for all time steps
        total_distance = (pos_x - self.kwargs["target"][0]) ** 2 + (pos_y - self.kwargs["target"][1]) ** 2

        # Calculate the distance (L2 norm) for all time steps
        total_distance = total_distance.sqrt()  # (B, T)

        # Only apply loss for positions within radius R of the target
        mask = (total_distance <= RADIUS)

        # Make sure the mask is float type
        mask = mask.float()

        # Apply the mask to compute the effective loss for all time steps
        effective_loss = total_distance * mask

        return effective_loss.mean(dim=1)

    def metrics(self, x, **kwargs):
        # if x is numpy array, convert it to torch tensor
        if isinstance(x, np.ndarray): x = torch.from_numpy(x)
        with torch.no_grad():
            return {
                "TargetGap": self.cal_value(x),
            }


class AdroitBlockGuide(GuideWithNormalizer):
    def forward(self, x, cond, t, dyn_model=None):
        value = self.cal_value(x, dyn_model=dyn_model, desired_goal=cond["desired_goal"])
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

    def euler_to_direction(self, theta_x, theta_y, theta_z):
        theta_y = theta_y + 1.5708

        theta_x = theta_x.unsqueeze(-1).unsqueeze(-1)  # (B, H, 1, 1)
        theta_y = theta_y.unsqueeze(-1).unsqueeze(-1)  # (B, H, 1, 1)
        theta_z = theta_z.unsqueeze(-1).unsqueeze(-1)  # (B, H, 1, 1)

        Rx = torch.cat([
            torch.tensor([[[1, 0, 0]]], dtype=torch.float32, device=theta_x.device).expand(theta_x.shape[0], theta_x.shape[1], -1, -1),
            torch.cat([torch.zeros_like(theta_x), torch.cos(theta_x), -torch.sin(theta_x)], dim=-1),
            torch.cat([torch.zeros_like(theta_x), torch.sin(theta_x), torch.cos(theta_x)], dim=-1)
        ], dim=-2)  # (B, H, 3, 3)

        Ry = torch.cat([
            torch.cat([torch.cos(theta_y), torch.zeros_like(theta_y), torch.sin(theta_y)], dim=-1),
            torch.tensor([[[0, 1, 0]]], dtype=torch.float32, device=theta_x.device).expand(theta_y.shape[0], theta_y.shape[1], -1, -1),
            torch.cat([-torch.sin(theta_y), torch.zeros_like(theta_y), torch.cos(theta_y)], dim=-1)
        ], dim=-2)  # (B, H, 3, 3)

        Rz = torch.cat([
            torch.cat([torch.cos(theta_z), -torch.sin(theta_z), torch.zeros_like(theta_z)], dim=-1),
            torch.cat([torch.sin(theta_z), torch.cos(theta_z), torch.zeros_like(theta_z)], dim=-1),
            torch.tensor([[[0, 0, 1]]], dtype=torch.float32, device=theta_x.device).expand(theta_z.shape[0], theta_z.shape[1], -1, -1)
        ], dim=-2)  # (B, H, 3, 3)

        # 合成旋转矩阵 R = Rz * Ry * Rx
        R = Rz @ Ry @ Rx

        # 初始方向向量（假设沿z轴）
        initial_direction = torch.tensor([0, 0, 1], dtype=torch.float32, device=theta_x.device).view(1, 1, 3)

        # 旋转后的方向
        obj_orien = torch.matmul(R, initial_direction.unsqueeze(-1)).squeeze(-1)

        return obj_orien

    def cal_value(self, x, without_normalizer=False, dyn_model=None, **kwargs):
        act_dim = 20

        normed_obs = x[:, :, act_dim:]
        normed_actions = x[:, :, :act_dim]
        value = self.guidance_fn(normed_obs, normed_actions, dyn_model=dyn_model, without_normalizer=without_normalizer, **kwargs)
        return value

    def guidance_fn(self, normed_obs,  normed_actions, dyn_model=None, without_normalizer=False, desired_goal=None):
        if not without_normalizer:
            assert desired_goal is not None, "desired_pen is not defined"
        q_dim = 30
        B, H = normed_obs.shape[:2]

        # unnormalize
        if not without_normalizer:
            obs = self.unnormalize(normed_obs, is_obs=True)
        else:
            obs = normed_obs

        # target_pos = np.pi * 2. / 3. * np.ones((B, H, normed_obs.shape[2]))
        # target_obs = torch.zeros((B, H, normed_obs.shape[2])).cuda()
        # target_pos = torch.tensor(target_pos).cuda()
        #

        # Extract object position and orientation
        achieved_goal = obs[:, :, -14:-7]
        obj_quant = achieved_goal[:, :, 3:] / torch.norm(achieved_goal[:, :, 3:], dim=2, keepdim=True)
        # obj_orien = self.euler_to_direction(obs[:, :, q_dim-3], obs[:, :, q_dim-2], obs[:, :, q_dim-1])
        # obj_orien = obj_orien / torch.norm(obj_orien, dim=2, keepdim=True)

        # desired_orien = obs[:, :, q_dim + 3:q_dim + 6] / torch.norm(obs[:, :, q_dim + 3:q_dim + 6], dim=2, keepdim=True)
        desired_orien = desired_goal[:, 3:].reshape(B, 1, 4).repeat(1, H, 1)
        desired_orien = desired_orien / torch.norm(desired_orien, dim=2, keepdim=True)

        target_orien = torch.zeros((B, H, 4)).cuda()
        for h in range(H):
            alpha = h / (H - 1)
            interpolated_value = (1 - alpha) * obj_quant[:, h] + alpha * desired_orien[:, h]
            target_orien[:, h, :] = interpolated_value
        # target_orien = desired_orien

        # # use z axis to justify whether contact, if the z did not change much, then mask is True
        # mask = (obj_pos[:, 1:, 2] - obj_pos[:, :-1, 2]) ** 2 < 0.01  # grasp
        #
        # mask = torch.cat([mask, torch.zeros(mask.size(0), 1, dtype=mask.dtype, device=mask.device)], dim=1)

        # Ensure orientation changes are driven by hand actions
        hand_pos = obs[:, :, :24]  # Assuming hand joint positions are the first 24 dimensions
        hand_velocity = torch.norm(hand_pos[:, 1:] - hand_pos[:, :-1], p=2, dim=2)
        hand_movement_mask = hand_velocity > 0.01  # Threshold to determine significant hand movement
        hand_movement_mask = torch.cat([hand_movement_mask,
                                        torch.zeros(hand_movement_mask.size(0), 1, dtype=hand_movement_mask.dtype,
                                                    device=hand_movement_mask.device)], dim=1)

        # Compute orientation alignment loss
        inner_product = torch.sum(obj_quant * target_orien, dim=2)
        # print("similarity: ", inner_product[:, -1])
        orientation_loss = inner_product
        # mse_loss = torch.norm(obj_orien - desired_orien, p=2, dim=2)
        # mse_loss = torch.mean(mse_loss, dim=1)
        # reward = -mse_loss * 10.

        # Apply mask to ensure orientation changes are linked to hand movement
        masked_loss = orientation_loss #* hand_movement_mask.float()
        masked_loss = torch.mean(masked_loss, dim=1)
        reward = masked_loss * 0.2

        hand_velocity_penalty = torch.mean(hand_velocity, dim=1)
        reward += hand_velocity_penalty * 0.5

        # # penalty for no action on little finger
        # little_finger_action = normed_actions[:, :, 16:21]
        # little_finger_action_penalty = torch.norm(little_finger_action, p=2, dim=2)
        # little_finger_action_penalty = torch.mean(little_finger_action_penalty, dim=1)
        # reward -= little_finger_action_penalty * 10.

        # obj_orien_velocity = torch.norm(obj_orien[:, 1:] - obj_orien[:, :-1], p=2, dim=2)
        # # velocity_penalty = torch.max(torch.sqrt(door_pos_velocity ** 2), dim=1)[0]
        # obj_orien_penalty = torch.mean(obj_orien_velocity, dim=1)
        # reward += obj_orien_penalty * 2.
        #
        # latch_pos_velocity = latch_pos[:, 1:] - latch_pos[:, :-1]
        # latch_velocity_penalty = torch.norm(latch_pos_velocity, p=2, dim=1)
        # reward -= latch_velocity_penalty  # * 2.

        if dyn_model is not None:
            s_t = normed_obs[:, :-1, :].reshape(B * (H - 1), -1)
            s_t_1 = normed_obs[:, 1:, :]
            a_t = normed_actions[:, :-1, :].reshape(B * (H - 1), -1)
            # predict the next state
            pred_t_1 = dyn_model(state=s_t, action=a_t).reshape(B, H - 1, -1)

            dyn_loss = torch.norm(s_t_1 - pred_t_1, p=2, dim=2)
            dyn_loss = torch.mean(dyn_loss, dim=1)

            reward += -dyn_loss * 0.1  # 0.5  # 0.1

        # pre-grasp reward
        # no need here

        return reward

    def metrics(self, x, **kwargs):
        # if x is numpy array, convert it to torch tensor
        if isinstance(x, np.ndarray): x = torch.from_numpy(x).cuda()
        with torch.no_grad():
            return {
                "block_pos": self.cal_value(x, without_normalizer=True),
            }
