import os
import gymnasium as gym
import wandb
import numpy as np
import torch
import torch.nn as nn
from typing import Any, Dict, Union
from datetime import datetime
from stable_baselines3 import DDPG
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.her.her_replay_buffer import HerReplayBuffer
from stable_baselines3.common.noise import NormalActionNoise


class ObservationClipWrapper(gym.ObservationWrapper):
    """Observation clipping wrapper [-200, 200]"""

    def __init__(self, env):
        super().__init__(env)
        self.low = -200
        self.high = 200

    def observation(self, obs):
        if isinstance(obs, dict):
            clipped_obs = {}
            for key, value in obs.items():
                if key in ['observation', 'desired_goal', 'achieved_goal']:
                    clipped_obs[key] = np.clip(value, self.low, self.high)
                else:
                    clipped_obs[key] = value
            return clipped_obs
        return np.clip(obs, self.low, self.high)


class NormalizedClipWrapper(gym.ObservationWrapper):
    """Normalized clipping wrapper [-5, 5]"""

    def __init__(self, env):
        super().__init__(env)
        self.low = -5
        self.high = 5

    def observation(self, obs):
        if isinstance(obs, dict):
            clipped_obs = {}
            for key, value in obs.items():
                if key in ['observation', 'desired_goal', 'achieved_goal']:
                    # 先归一化，再裁剪
                    normalized = value / 40.0  # 根据原始观察值范围调整
                    clipped_obs[key] = np.clip(normalized, self.low, self.high)
                else:
                    clipped_obs[key] = value
            return clipped_obs
        return np.clip(obs / 40.0, self.low, self.high)


class WandbCallback(BaseCallback):
    def __init__(self, verbose: int = 1):
        super().__init__(verbose)
        self.episode_rewards = []
        self.episode_lengths = []
        self._episode_reward = 0
        self._episode_length = 0
        self.success_rate_window = []

    def _on_step(self) -> bool:
        try:
            reward = self.locals.get("rewards", 0)
            if isinstance(reward, (list, np.ndarray)):
                reward = reward[0]

            self._episode_reward += reward
            self._episode_length += 1

            done = self.locals.get("dones", False)
            if isinstance(done, (list, np.ndarray)):
                done = done[0]

            infos = self.locals.get("infos", {})
            if isinstance(infos, list):
                info = infos[0]
            else:
                info = infos

            if done:
                self.episode_rewards.append(self._episode_reward)
                self.episode_lengths.append(self._episode_length)

                is_success = info.get("is_success", 0)
                self.success_rate_window.append(is_success)
                if len(self.success_rate_window) > 100:
                    self.success_rate_window.pop(0)

                metrics = {
                    "train/episode_reward": self._episode_reward,
                    "train/episode_length": self._episode_length,
                    "train/mean_100ep_reward": np.mean(self.episode_rewards[-100:]),
                    "train/success_rate": np.mean(self.success_rate_window),
                    "train/mean_100ep_length": np.mean(self.episode_lengths[-100:]),
                }

                wandb.log(metrics, step=self.num_timesteps)

                self._episode_reward = 0
                self._episode_length = 0

        except Exception as e:
            print(f"Debug - Error in _on_step: {e}")

        return True


def make_env(env_id: str, rank: int = 0, seed: int = 0) -> callable:
    """创建环境的工厂函数"""

    def _init() -> gym.Env:
        env = gym.make(env_id, max_episode_steps=50)
        env = Monitor(env)
        # 按照论文中的顺序应用包装器
        env = ObservationClipWrapper(env)
        env = NormalizedClipWrapper(env)
        env.reset(seed=seed + rank)
        return env

    return _init


def train():
    config = {
        "env_id": "HandManipulateBlock-v1",
        "total_timesteps": 2_000_000,
        "save_freq": 50000,
        "eval_freq": 10000,
        "n_eval_episodes": 10,

        # DDPG和网络参数 (来自论文)
        "policy_kwargs": {
            "net_arch": {
                "pi": [256, 256, 256],  # 3 layers with 256 units each
                "qf": [256, 256, 256]
            },
            "activation_fn": nn.ReLU,
            "optimizer_class": torch.optim.Adam,
            "optimizer_kwargs": {"eps": 1e-5}
        },

        # 优化器参数
        "learning_rate": 1e-3,  # Adam with 1e-3
        "batch_size": 256,  # Batch size: 256
        "buffer_size": 1_000_000,  # Buffer size: 10^6
        "gamma": 0.95,  # Polyak-averaging coefficient
        "tau": 0.05,  # 1 - polyak coefficient
        "learning_starts": 10000,
        "train_freq": (1, "episode"),  # Update after each episode
        "gradient_steps": 40,  # Batches per cycle: 40

        # 噪声和探索参数
        "action_noise_std": 0.2,  # Scale of additive Gaussian noise
        "random_exploration": 0.3,  # Probability of random actions

        # HER参数
        "her_kwargs": {
            "n_sampled_goal": 4,
            "goal_selection_strategy": "future",
            "handle_timeout_termination": True,
        },

        "device": "cuda" if torch.cuda.is_available() else "cpu",
    }

    # 初始化wandb
    wandb.init(
        project="shadow-hand-training",
        config=config,
        name=f"ddpg_her_paper_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
    )

    save_path = os.path.join("training_results", datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(save_path, exist_ok=True)

    env = DummyVecEnv([make_env(config["env_id"])])
    eval_env = DummyVecEnv([make_env(config["env_id"])])

    # 创建动作噪声
    n_actions = env.action_space.shape[0]
    action_noise = NormalActionNoise(
        mean=np.zeros(n_actions),
        sigma=config["action_noise_std"] * np.ones(n_actions)
    )

    # 创建DDPG模型
    model = DDPG(
        "MultiInputPolicy",
        env,
        replay_buffer_class=HerReplayBuffer,
        replay_buffer_kwargs=config["her_kwargs"],
        learning_rate=config["learning_rate"],
        buffer_size=config["buffer_size"],
        learning_starts=config["learning_starts"],
        batch_size=config["batch_size"],
        tau=config["tau"],
        gamma=config["gamma"],
        train_freq=config["train_freq"],
        gradient_steps=config["gradient_steps"],
        action_noise=action_noise,
        policy_kwargs=config["policy_kwargs"],
        device=config["device"],
        tensorboard_log=os.path.join(save_path, "tensorboard"),
        verbose=1
    )

    # 配置回调函数
    callbacks = [
        WandbCallback(),
        EvalCallback(
            eval_env,
            best_model_save_path=save_path,
            log_path=save_path,
            eval_freq=config["eval_freq"],
            n_eval_episodes=config["n_eval_episodes"],
            deterministic=True,
            render=False,
            verbose=1
        )
    ]

    try:
        # 训练模型
        model.learn(
            total_timesteps=config["total_timesteps"],
            callback=callbacks,
            log_interval=10
        )

        # 保存最终模型
        final_model_path = os.path.join(save_path, "final_model.zip")
        model.save(final_model_path)

        # 最终评估
        mean_reward, std_reward = evaluate_policy(
            model,
            eval_env,
            n_eval_episodes=config["n_eval_episodes"],
            deterministic=True
        )

        wandb.log({
            "final/mean_reward": mean_reward,
            "final/std_reward": std_reward
        })

        print(f"Training completed. Final model saved to {final_model_path}")
        print(f"Final evaluation: Mean reward = {mean_reward:.2f} +/- {std_reward:.2f}")

    except Exception as e:
        print(f"Training interrupted: {e}")
        model.save(os.path.join(save_path, "interrupted_model.zip"))

    finally:
        env.close()
        eval_env.close()
        wandb.finish()


if __name__ == "__main__":
    train()
