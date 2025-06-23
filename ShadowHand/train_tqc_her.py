import os
import gymnasium as gym
import wandb
import numpy as np
import torch
import torch.nn as nn
from typing import Any, Dict
from datetime import datetime
from sb3_contrib import TQC
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import DummyVecEnv, VecVideoRecorder, VecNormalize
from stable_baselines3.her.her_replay_buffer import HerReplayBuffer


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
            rewards = self.locals.get("rewards")
            dones = self.locals.get("dones")
            infos = self.locals.get("infos")

            if rewards is not None:
                reward = rewards if isinstance(rewards, (int, float)) else rewards[0]
                self._episode_reward += reward
                self._episode_length += 1

            if dones is not None:
                done = dones if isinstance(dones, bool) else dones[0]
                if done:
                    if isinstance(infos, list):
                        info = infos[0]
                    else:
                        info = infos

                    is_success = info.get("is_success", 0)
                    self.episode_rewards.append(self._episode_reward)
                    self.episode_lengths.append(self._episode_length)
                    self.success_rate_window.append(float(is_success))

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
    def _init() -> gym.Env:
        env = gym.make(env_id, max_episode_steps=100, render_mode="rgb_array")
        env = Monitor(env)
        env.reset(seed=seed + rank)
        return env

    return _init


def train():
    config = {
        "env_id": "HandManipulateBlockRotateXYZ-v1",
        "total_timesteps": 3_000_000,
        "seed": 4,
        "algo": "TQC",
        # 优化器参数
        "learning_rate": 1e-3,
        "batch_size": 2048,
        "buffer_size": 1_000_000,
        "learning_starts": 100,
        "gamma": 0.95,
        "tau": 0.05,
        "train_freq": 1,
        "gradient_steps": 1,
        # TQC特有参数
        "top_quantiles_to_drop_per_net": 2,
        "policy_kwargs": {
            "net_arch": [512, 512, 512],
            "n_critics": 2
        },
        # SAC/TQC共有参数
        "ent_coef": "auto",
        "target_entropy": -20.0,  # -dim(A)
        "use_sde": False,
        "use_sde_at_warmup": False,
        "sde_sample_freq": -1,
        # HER参数
        "replay_buffer_class": HerReplayBuffer,
        "replay_buffer_kwargs": {
            "handle_timeout_termination": True,
            "goal_selection_strategy": "future",
            "n_sampled_goal": 4,
        },
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "verbose": 1
    }

    # 初始化wandb
    wandb.init(
        project="shadow-hand-training",
        config=config,
        name=f"tqc_her_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
    )

    # 创建保存路径
    save_path = os.path.join("training_results", datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(save_path, exist_ok=True)

    # 创建环境
    env = DummyVecEnv([make_env(config["env_id"], seed=config["seed"])])

    # # 添加视频录制
    # env = VecVideoRecorder(
    #     env,
    #     save_path,
    #     record_video_trigger=lambda x: x % 2000 == 0,
    #     video_length=200
    # )

    # 添加向量化标准化
    env = VecNormalize(env, norm_obs=True, norm_reward=True)

    # 创建模型
    model = TQC(
        "MultiInputPolicy",
        env,
        learning_rate=config["learning_rate"],
        buffer_size=config["buffer_size"],
        learning_starts=config["learning_starts"],
        batch_size=config["batch_size"],
        tau=config["tau"],
        gamma=config["gamma"],
        train_freq=config["train_freq"],
        gradient_steps=config["gradient_steps"],
        action_noise=None,
        replay_buffer_class=config["replay_buffer_class"],
        replay_buffer_kwargs=config["replay_buffer_kwargs"],
        policy_kwargs=config["policy_kwargs"],
        ent_coef=config["ent_coef"],
        target_entropy=config["target_entropy"],
        top_quantiles_to_drop_per_net=config["top_quantiles_to_drop_per_net"],
        use_sde=config["use_sde"],
        use_sde_at_warmup=config["use_sde_at_warmup"],
        sde_sample_freq=config["sde_sample_freq"],
        tensorboard_log=os.path.join(save_path, "tensorboard"),
        device=config["device"],
        verbose=config["verbose"]
    )

    # 回调函数
    callbacks = [
        WandbCallback(),
        EvalCallback(
            env,
            best_model_save_path=save_path,
            log_path=save_path,
            eval_freq=10000,
            n_eval_episodes=10,
            deterministic=True,
            render=False,
            verbose=1
        )
    ]

    try:
        model.learn(
            total_timesteps=config["total_timesteps"],
            callback=callbacks,
            log_interval=10
        )

        final_model_path = os.path.join(save_path, "final_model.zip")
        model.save(final_model_path)

        mean_reward, std_reward = evaluate_policy(
            model,
            env,
            n_eval_episodes=10,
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
        wandb.finish()


if __name__ == "__main__":
    train()
