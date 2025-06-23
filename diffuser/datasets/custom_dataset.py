import pdb

import gymnasium as gym
import h5py
from tqdm import tqdm


def get_keys(h5file):
    keys = []

    def visitor(name, item):
        if isinstance(item, h5py.Dataset):
            keys.append(name)

    h5file.visititems(visitor)
    return keys

key_map = {
    'observation': 'observations',
    'action': 'actions',
    'reward': 'rewards',
    'terminal': 'terminals',
    'info/timeout': 'timeouts',
    'info/achieved_goal': 'infos/achieved_goal',
    'info/desired_goal': 'infos/desired_goal',
    'info/is_success': 'infos/is_success',
    'info/object_qvel': 'infos/object_q_vel',
    'info/robot_qpos': 'infos/robot_q_pos',
    'info/robot_qvel': 'infos/robot_q_vel',
}


class HandManipulateBlockEnv:
    def __init__(self, base_env):
        self.base_env = base_env  # 将原始环境作为一个属性

    def __getattr__(self, name):
        # 当访问不存在的属性或方法时，自动转发给 base_env
        return getattr(self.base_env, name)

    def seed(self, seed=None):
        return self.base_env.reset(seed=seed)

    def get_normalized_score(self, score):
        if (self.ref_max_score is None) or (self.ref_min_score is None):
            raise ValueError("Reference score not provided for env")
        return (score - self.ref_min_score) / (self.ref_max_score - self.ref_min_score)

    def get_dataset(self, h5path=None):
        if h5path is None:
            raise ValueError("Offline env not configured with a dataset URL.")

        data_dict = {}
        with h5py.File(h5path, 'r') as dataset_file:
            for k in tqdm(get_keys(dataset_file), desc="load datafile"):
                if key_map[k] == 'timeouts':
                    continue
                try:  # first try loading as an array
                    data_dict[key_map[k]] = dataset_file[k][:].squeeze()
                except ValueError as e:  # try loading as a scalar
                    data_dict[key_map[k]] = dataset_file[k][()].squeeze()

        # Run a few quick sanity checks
        for key in ['observations', 'actions', 'rewards', 'terminals']:
            assert key in data_dict, 'Dataset is missing key %s' % key
        N_samples = data_dict['observations'].shape[0]
        if self.observation_space.shape is not None:
            assert data_dict['observations'].shape[1:] == self.observation_space.shape, \
                'Observation shape does not match env: %s vs %s' % (
                    str(data_dict['observations'].shape[1:]), str(self.observation_space.shape))
        assert data_dict['actions'].shape[1:] == self.action_space.shape, \
            'Action shape does not match env: %s vs %s' % (
                str(data_dict['actions'].shape[1:]), str(self.action_space.shape))
        if data_dict['rewards'].shape == (N_samples, 1):
            data_dict['rewards'] = data_dict['rewards'][:, 0]
        assert data_dict['rewards'].shape == (N_samples,), 'Reward has wrong shape: %s' % (
            str(data_dict['rewards'].shape))
        if data_dict['terminals'].shape == (N_samples, 1):
            data_dict['terminals'] = data_dict['terminals'][:, 0]
        assert data_dict['terminals'].shape == (N_samples,), 'Terminals has wrong shape: %s' % (
            str(data_dict['rewards'].shape))
        return data_dict

    def get_dataset_chunk(self, chunk_id, h5path=None):
        """
        Returns a slice of the full dataset.

        Args:
            chunk_id (int): An integer representing which slice of the dataset to return.

        Returns:
            A dictionary containing observations, actions, rewards, and terminals.
        """
        if h5path is None:
            raise ValueError("Offline env not configured with a dataset URL.")

        dataset_file = h5py.File(h5path, 'r')

        if 'virtual' not in dataset_file.keys():
            raise ValueError('Dataset is not a chunked dataset')
        available_chunks = [int(_chunk) for _chunk in list(dataset_file['virtual'].keys())]
        if chunk_id not in available_chunks:
            raise ValueError('Chunk id not found: %d. Available chunks: %s' % (chunk_id, str(available_chunks)))

        load_keys = ['observations', 'actions', 'rewards', 'terminals']
        data_dict = {k: dataset_file['virtual/%d/%s' % (chunk_id, k)][:] for k in load_keys}
        dataset_file.close()
        return data_dict
