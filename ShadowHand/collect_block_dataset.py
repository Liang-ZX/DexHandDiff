import gymnasium as gym
import numpy as np
from stable_baselines3 import SAC
import h5py
from collections import defaultdict


def collect_d4rl_format_data(model, env, n_trajectories=1000):
    # 创建与D4RL一致的数据结构
    dataset = defaultdict(list)
    trajectories = []

    # 收集轨迹
    for _ in range(n_trajectories):
        trajectory = defaultdict(list)
        obs, _ = env.reset()
        done = False

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            # 保存与D4RL一致的数据项
            trajectory['observations'].append(obs)
            trajectory['actions'].append(action)
            trajectory['rewards'].append(reward)
            trajectory['terminals'].append(done)
            # next_obs会在后面处理

            obs = next_obs

        # 添加最后一个观测
        trajectory['next_observations'] = trajectory['observations'][1:] + [next_obs]

        # 转换为numpy数组
        for k, v in trajectory.items():
            trajectory[k] = np.array(v)

        trajectories.append(trajectory)

    # 合并所有轨迹
    for k in ['observations', 'actions', 'rewards', 'terminals', 'next_observations']:
        dataset[k] = np.concatenate([t[k] for t in trajectories])

    # 添加D4RL特有的字段
    dataset['timeouts'] = np.zeros_like(dataset['terminals'])  # D4RL区分terminal和timeout

    # 计算一些统计信息
    lengths = [len(t['rewards']) for t in trajectories]

    # 添加元数据
    dataset['metadata'] = {
        'algorithm': 'SAC',  # 或其他算法名称
        'iteration': 'expert',  # 对应专家数据
        'total_timesteps': sum(lengths),
        'num_trajectories': n_trajectories,
        'average_return': np.mean([np.sum(t['rewards']) for t in trajectories]),
        'std_return': np.std([np.sum(t['rewards']) for t in trajectories]),
        'success_rate': np.mean([np.max(t['rewards']) > REWARD_THRESHOLD for t in trajectories])
    }

    return dataset


def save_d4rl_format(dataset, filename):
    """按D4RL格式保存数据集"""
    with h5py.File(filename, 'w') as f:
        # 保存主要数据
        for k in ['observations', 'actions', 'rewards', 'terminals', 'timeouts', 'next_observations']:
            f.create_dataset(k, data=dataset[k], compression='gzip')

        # 保存元数据
        metadata_grp = f.create_group('metadata')
        for k, v in dataset['metadata'].items():
            if isinstance(v, dict):
                sub_grp = metadata_grp.create_group(k)
                for sub_k, sub_v in v.items():
                    sub_grp.attrs[sub_k] = sub_v
            else:
                metadata_grp.attrs[k] = v


# 主流程
def main():
    # 创建环境
    env = gym.make("HandManipulateBlock-v1")

    # 创建并训练模型
    model = SAC(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        buffer_size=1000000,
        batch_size=256,
        ent_coef='auto',
        gamma=0.99,
        tau=0.005,
        policy_kwargs=dict(
            net_arch=dict(pi=[256, 256], qf=[256, 256])
        ),
        verbose=1
    )

    # 训练模型
    model.learn(total_timesteps=10000000)

    # 收集数据
    dataset = collect_d4rl_format_data(model, env)

    # 保存数据
    save_d4rl_format(dataset, 'hand_manipulate_block_expert.hdf5')


# 数据验证函数
def validate_d4rl_format(filename):
    """验证保存的数据集格式是否符合D4RL标准"""
    with h5py.File(filename, 'r') as f:
        # 检查必要的键是否存在
        required_keys = [
            'observations',
            'actions',
            'rewards',
            'terminals',
            'timeouts',
            'next_observations'
        ]

        for k in required_keys:
            assert k in f.keys(), f'Missing key: {k}'

        # 检查数据维度一致性
        N = len(f['observations'])
        for k in required_keys:
            assert len(f[k]) == N, f'Inconsistent length for {k}'

        # 检查元数据
        assert 'metadata' in f.keys(), 'Missing metadata'

        print(f'Dataset validated successfully. Total transitions: {N}')
