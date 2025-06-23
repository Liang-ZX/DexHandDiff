import os
import collections
import numpy as np
import gym
import pdb
from .custom_dataset import HandManipulateBlockEnv
from scipy.spatial.transform import Rotation

from contextlib import (
    contextmanager,
    redirect_stderr,
    redirect_stdout,
)


@contextmanager
def suppress_output():
    """
        A context manager that redirects stdout and stderr to devnull
        https://stackoverflow.com/a/52442331
    """
    with open(os.devnull, 'w') as fnull:
        with redirect_stderr(fnull) as err, redirect_stdout(fnull) as out:
            yield (err, out)


with suppress_output():
    ## d4rl prints out a variety of warnings
    import d4rl


def quaternion_to_euler(q):
    # scipy [x,y,z,w]
    q_scipy = [q[1], q[2], q[3], q[0]]
    rot = Rotation.from_quat(q_scipy)
    euler = rot.as_euler('xyz', degrees=False)
    return euler

# -----------------------------------------------------------------------------#
# -------------------------------- general api --------------------------------#
# -----------------------------------------------------------------------------#
def env_map(env_name):
    '''
        map D4RL dataset names to custom fully-observed
        variants for rendering
    '''
    if 'halfcheetah' in env_name:
        return 'HalfCheetahFullObs-v2'
    elif 'hopper' in env_name:
        return 'HopperFullObs-v2'
    elif 'walker2d' in env_name:
        return 'Walker2dFullObs-v2'
    elif 'kitchen' in env_name:
        return "FrankaKitchen-v1"
    elif 'door' in env_name:
        return "AdroitHandDoor-v1"
    elif 'hammer' in env_name:
        return "AdroitHandHammer-v1"
    elif 'pen' in env_name:
        return "AdroitHandPen-v1"
    elif 'relocate' in env_name:
        return "AdroitHandRelocate-v1"
    elif 'block' in env_name:
        return "HandManipulateBlockRotateZ-v1"
    else:
        return env_name


def load_environment(name):
    if type(name) != str:
        ## name is already an environment
        return name
    with suppress_output():
        # wrapped_env = gym.make(name)
        # name = env_map(name)
        if "block" in name:
            import gymnasium as gym
            base_env = gym.make(env_map(name))
            wrapped_env = HandManipulateBlockEnv(base_env)
            env = wrapped_env
        else:
            import gym
            wrapped_env = gym.make(name)
            env = wrapped_env.unwrapped
    env.max_episode_steps = wrapped_env._max_episode_steps
    env.name = name
    return env


def get_dataset(env, custom_ds_path=None):
    if custom_ds_path is None:
        dataset = env.get_dataset()
    else:
        dataset = env.get_dataset(custom_ds_path)
        print("#####")
        print(f"replaced dataset with {custom_ds_path}")
    if 'antmaze' in str(env).lower():
        ## the antmaze-v0 environments have a variety of bugs
        ## involving trajectory segmentation, so manually reset
        ## the terminal and timeout fields
        dataset = antmaze_fix_timeouts(dataset)
        dataset = antmaze_scale_rewards(dataset)
        get_max_delta(dataset)

    return dataset


def sequence_dataset(env, preprocess_fn, custom_ds_path=None):
    """
    Returns an iterator through trajectories.
    Args:
        env: An OfflineEnv object.
        dataset: An optional dataset to pass in for processing. If None,
            the dataset will default to env.get_dataset()
        **kwargs: Arguments to pass to env.get_dataset().
    Returns:
        An iterator through dictionaries with keys:
            observations
            actions
            rewards
            terminals
    """
    dataset = get_dataset(env, custom_ds_path=custom_ds_path)
    dataset = preprocess_fn(dataset)

    N = dataset['rewards'].shape[0]
    data_ = collections.defaultdict(list)

    # The newer version of the dataset adds an explicit
    # timeouts field. Keep old method for backwards compatability.
    use_timeouts = 'timeouts' in dataset

    episode_step = 0
    flag, deprecated = False, False
    for i in range(N):
        done_bool = bool(dataset['terminals'][i])
        if use_timeouts:
            final_timestep = dataset['timeouts'][i]
        else:
            final_timestep = (episode_step == env._max_episode_steps - 1)

        if 'pen' in env.name:
            desired_orien = dataset['observations'][i][36:39]
            if desired_orien[0] < 0:  # TODO:important left side
                continue

        if 'block' in env.name:
            dataset['terminals'][i] = False
            target_quanternion = dataset['infos/desired_goal'][i][3:]
            target_euler = quaternion_to_euler(target_quanternion)
            if target_euler[2] < 0:
                continue

        if 'relocate' in env.name:
            pos_diff = dataset['observations'][i][30:]
            if flag is False:
                flag = True
                if pos_diff[3] < 0:
                    deprecated = True

            if done_bool or final_timestep:
                flag = False
                old_deprecated = deprecated
                deprecated = False
                if old_deprecated:
                    continue
            if deprecated:
                continue

        for k in dataset:
            if 'metadata' in k: continue
            if 'info' in k:
                if 'robot_q_pos' in k:
                    robot_qpos = dataset['observations'][i][:24]
                    data_['qpos'].append(robot_qpos)
                elif 'robot_q_vel' in k:
                    object_qvel = dataset['observations'][i][48:]
                    robot_qvel = dataset['observations'][i][24:48]
                    data_['qvel'].append(np.concatenate([robot_qvel, object_qvel]))
                elif 'achieved_goal' in k:
                    data_['achieved_goal'].append(dataset[k][i])
                elif 'desired_goal' in k:
                    data_['desired_goal'].append(dataset[k][i])
                elif 'hand_qpos' in k:
                    data_['hand_qpos'].append(dataset[k][i])
                elif 'qpos' in k:
                    data_['qpos'].append(dataset[k][i])
                elif 'qvel' in k:
                    data_['qvel'].append(dataset[k][i])
                elif 'door_body_pos' in k:
                    data_['door_body_pos'].append(dataset[k][i])
                elif 'board_pos' in k:
                    data_['board_pos'].append(dataset[k][i])
                continue
            data_[k].append(dataset[k][i])

        if done_bool or final_timestep:
            episode_step = 0
            episode_data = {}
            for k in data_:
                episode_data[k] = np.array(data_[k])
            if 'maze2d' in env.name:
                episode_data = process_maze2d_episode(episode_data)

            # TODO pay attention
            if 'pen' in env.name:
                pen_orien = episode_data['observations'][:, 33:36]
                desired_orien = episode_data['observations'][:, 36:39]
                episode_data['observations'] = np.concatenate((episode_data['qpos'], pen_orien, desired_orien), axis=-1)
            elif 'door' in env.name:
                palm_pos = episode_data['observations'][:, 29:32]
                handle_pos = episode_data['observations'][:, 32:35]
                episode_data['observations'] = np.concatenate((episode_data['qpos'], palm_pos, handle_pos), axis=-1)
                # episode_data['observations'] = episode_data['qpos']
            elif 'relocate' in env.name:
                diff_pos = episode_data['observations'][:, 30:]
                episode_data['observations'] = np.concatenate((episode_data['qpos'], diff_pos), axis=-1)
            elif 'hammer' in env.name:
                q_dim = 33
                other_obs = episode_data['observations'][:, q_dim:]  # palm_pos, obj_pos, obj_rot, target_pos, np.array([nail_impact]) [-1.0, 1.0]
                episode_data['observations'] = np.concatenate((episode_data['qpos'], other_obs), axis=-1)
                # episode_data['observations'] = episode_data['qpos']
            elif 'block' in env.name:
                episode_data['observations'] = np.concatenate((episode_data['observations'], episode_data['desired_goal']), axis=-1)
            else:
                episode_data['observations'] = episode_data['qpos']

            # episode_data['observations'] = np.concatenate((episode_data['qpos'], episode_data['door_body_pos']), axis=-1)

            # episode_data['observations'] = np.concatenate([episode_data['qpos'], episode_data['qvel']], axis=-1)
            del episode_data['qpos'], episode_data['qvel']
            yield episode_data
            data_ = collections.defaultdict(list)

        episode_step += 1

# -----------------------------------------------------------------------------#
# -------------------------------- maze2d fixes -------------------------------#
# -----------------------------------------------------------------------------#

def process_maze2d_episode(episode):
    '''
        adds in `next_observations` field to episode
    '''
    assert 'next_observations' not in episode
    length = len(episode['observations'])
    next_observations = episode['observations'][1:].copy()
    for key, val in episode.items():
        episode[key] = val[:-1]
    episode['next_observations'] = next_observations
    return episode
