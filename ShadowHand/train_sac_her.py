import os
import gymnasium as gym
import wandb
import numpy as np
import torch
from typing import Any, Dict, Union
from datetime import datetime
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from stable_baselines3.her.her_replay_buffer import HerReplayBuffer


class WandbCallback(BaseCallback):
    def __init__(self, verbose: int = 1):
        super().__init__(verbose)
        self.episode_rewards = []
        self.episode_lengths = []
        self._episode_reward = 0
        self._episode_length = 0
        self.success_rate_window = []
        self.first_step = True

    def _on_step(self) -> bool:
        if self.first_step:
            print("Debug - locals keys:", self.locals.keys())
            print("Debug - infos structure:", self.locals.get("infos", {}))
            print("Debug - env_output structure:", self.locals.get("env_output", None))
            self.first_step = False

        try:
            # 尝试不同的方式获取reward
            if "env_output" in self.locals:
                reward = self.locals["env_output"][1]
            elif "_last_obs" in self.locals.get("infos", {}):
                transition = self.locals["infos"]["_last_obs"]
                reward = transition[1]
            else:
                reward = self.locals.get("rewards", 0)

            self._episode_reward += reward
            self._episode_length += 1

            # 检查终止信号
            terminated = False
            truncated = False
            info = {}

            if "env_output" in self.locals:
                terminated = self.locals["env_output"][2]
                truncated = self.locals["env_output"][3]
                info = self.locals["env_output"][4]
            elif "_last_obs" in self.locals.get("infos", {}):
                transition = self.locals["infos"]["_last_obs"]
                terminated = transition[2]
                truncated = transition[3]
                info = transition[4]
            else:
                terminated = self.locals.get("dones", False)

            if terminated or truncated:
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
            print(f"Debug - locals keys: {self.locals.keys()}")
            if "infos" in self.locals:
                print(f"Debug - infos keys: {self.locals['infos'].keys()}")

        return True


class HERShadowHandEnv(gym.Wrapper):
    """
    Shadow Hand环境的HER包装器
    """

    def __init__(self, env):
        super().__init__(env)
        assert hasattr(env, 'compute_reward'), "Environment must be a GoalEnv"

    def compute_reward(self, achieved_goal, desired_goal, info):
        """计算奖励"""
        return self.env.compute_reward(achieved_goal, desired_goal, info)

    def reset(self, **kwargs):
        return self.env.reset(**kwargs)

    def step(self, action):
        return self.env.step(action)


def make_env(env_id: str, rank: int = 0, seed: int = 0) -> callable:
    """创建环境的工厂函数"""

    def _init() -> gym.Env:
        env = gym.make(env_id, max_episode_steps=100)  # 设置最大步数
        env = Monitor(env)  # 添加监控器
        env = HERShadowHandEnv(env)  # 添加HER包装器
        env.reset(seed=seed + rank)  # 设置随机种子
        return env

    return _init


def create_envs(env_id: str, num_envs: int = 1) -> Union[SubprocVecEnv, DummyVecEnv]:
    """创建向量化环境"""
    env_fns = [make_env(env_id, i) for i in range(num_envs)]
    if num_envs > 1:
        return SubprocVecEnv(env_fns)
    else:
        return DummyVecEnv(env_fns)


def train():
    # 训练配置
    config = {
        "env_id": "HandManipulateBlock-v1",
        "total_timesteps": 1_000_000,
        "save_freq": 50000,
        "eval_freq": 50000,
        "n_eval_episodes": 10,
        "num_envs": 1,
        # SAC参数
        "learning_rate": 2e-4,  # 3e-4
        "batch_size": 512,  # 256
        "buffer_size": 2_000_000,  # 1000000
        "learning_starts": 1000,
        "gamma": 0.95,
        "tau": 0.05,
        "train_freq": 1,
        "gradient_steps": 1,
        "ent_coef": "auto",
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        # HER参数
        "her_kwargs": {
            "n_sampled_goal": 8,  # 每个真实样本采样的目标数  # 4
            "goal_selection_strategy": "future",  # 采样策略：从同一轨迹的未来状态采样
            "handle_timeout_termination": True,  # 使用在线采样
        },
        # 网络架构
        "policy_kwargs": {
            "net_arch": {
                "pi": [512, 512, 256],  # 策略网络
                "qf": [512, 512, 256]  # Q函数网络
                # "pi": [256, 256, 256],  # 策略网络
                # "qf": [256, 256, 256]  # Q函数网络
            },
            "optimizer_class": torch.optim.Adam,
            "optimizer_kwargs": {"eps": 1e-5},
        }
    }

    # 初始化wandb
    wandb.init(
        project="shadow-hand-training",
        config=config,
        name=f"sac_her_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
    )

    # 创建保存目录
    save_path = os.path.join("training_results", datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(save_path, exist_ok=True)

    # 创建环境
    env = create_envs(config["env_id"], config["num_envs"])
    eval_env = create_envs(config["env_id"], 1)

    # 创建SAC模型
    model = SAC(
        "MultiInputPolicy",
        env,
        replay_buffer_class=HerReplayBuffer,  # 使用HER回放缓冲区
        replay_buffer_kwargs=config["her_kwargs"],
        learning_rate=config["learning_rate"],
        batch_size=config["batch_size"],
        buffer_size=config["buffer_size"],
        learning_starts=config["learning_starts"],
        gamma=config["gamma"],
        tau=config["tau"],
        train_freq=config["train_freq"],
        gradient_steps=config["gradient_steps"],
        ent_coef=config["ent_coef"],
        device=config["device"],
        policy_kwargs=config["policy_kwargs"],
        tensorboard_log=os.path.join(save_path, "tensorboard"),
        verbose=1
    )

    # 创建回调函数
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
        # 保存中断时的模型
        interrupted_model_path = os.path.join(save_path, "interrupted_model.zip")
        model.save(interrupted_model_path)
        print(f"Interrupted model saved to {interrupted_model_path}")

    finally:
        # 关闭环境和wandb
        env.close()
        eval_env.close()
        wandb.finish()


if __name__ == "__main__":
    train()