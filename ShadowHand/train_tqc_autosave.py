import os
import pdb

import gymnasium as gym
import wandb
import numpy as np
import torch
import torch.nn as nn
from typing import Any, Dict, Optional, Tuple
from datetime import datetime
from sb3_contrib import TQC
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.her.her_replay_buffer import HerReplayBuffer


class CheckpointCallback(BaseCallback):
    """
    保存检查点的回调函数
    """

    def __init__(self, save_freq: int, save_path: str, name_prefix: str = "rl_model", verbose: int = 1):
        super().__init__(verbose)
        self.save_freq = save_freq
        self.save_path = save_path
        self.name_prefix = name_prefix

    def _init_callback(self) -> None:
        # 创建保存路径
        if self.save_path is not None:
            os.makedirs(self.save_path, exist_ok=True)

    def _on_step(self) -> bool:
        if self.n_calls % self.save_freq == 0:
            path = os.path.join(
                self.save_path,
                f"{self.name_prefix}_{self.num_timesteps}_steps.zip"
            )
            self.model.save(path)

            # # 保存回放缓冲区
            # buffer_path = path.replace('.zip', '_replay_buffer.pkl')
            # self.model.replay_buffer.save(buffer_path)

            # 同时保存环境标准化的统计数据
            if isinstance(self.training_env, VecNormalize):
                path_norm = os.path.join(
                    self.save_path,
                    f"{self.name_prefix}_{self.num_timesteps}_steps_env_norm.pkl"
                )
                self.training_env.save(path_norm)

            if self.verbose > 1:
                print(f"Saving model checkpoint to {path}")
        return True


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


def get_latest_checkpoint(dir_path: str) -> Optional[Tuple[str, str]]:
    """
    获取最新的检查点文件
    返回模型文件路径和对应的环境标准化文件路径
    """
    if not os.path.exists(dir_path):
        return None

    # 查找所有检查点文件
    checkpoints = [f for f in os.listdir(dir_path) if f.endswith('.zip') and 'steps.zip' in f]
    if not checkpoints:
        return None

    # 解析步数并找到最新的检查点
    latest = max(checkpoints, key=lambda x: int(x.split('_')[-2]))
    model_path = os.path.join(dir_path, latest)

    # 查找对应的环境标准化文件
    env_norm_path = os.path.join(dir_path, latest.replace('.zip', '_env_norm.pkl'))
    if os.path.exists(env_norm_path):
        return model_path, env_norm_path
    return model_path, None


def train(resume_path: Optional[str] = None):
    config = {
        "env_id": "HandManipulateBlockRotateXYZ-v1",
        "total_timesteps": 3_000_000,
        "seed": 4,
        "algo": "TQC",
        # 优化器参数
        "learning_rate": 1e-3,
        "batch_size": 2048,
        "buffer_size": 1_000_000,
        "learning_starts": 100 if not resume_path else 1000,
        "warm_start_steps": 1000,  # 新增：热启动步数
        "gamma": 0.95,
        "tau": 0.05,
        "train_freq": 1,
        "gradient_steps": 1,
        # 检查点保存频率
        "checkpoint_freq": 50000,  # 每10000步保存一次
        # TQC特有参数
        "top_quantiles_to_drop_per_net": 2,
        "policy_kwargs": {
            "net_arch": [512, 512, 512],
            "n_critics": 2
        },
        # SAC/TQC共有参数
        "ent_coef": "auto",
        "target_entropy": -20.0,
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
        resume=True if resume_path else False
    )

    save_path = os.path.join("tqc_training_results", datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(save_path, exist_ok=True)

    # 创建环境
    env = DummyVecEnv([make_env(config["env_id"], seed=config["seed"])])
    env = VecNormalize(env, norm_obs=True, norm_reward=True)

    # 如果是继续训练，加载已有模型和环境标准化状态
    if resume_path:
        print(f"Resuming training from {resume_path}")
        model = TQC.load(
            resume_path,
            env=env,
            device=config["device"],
            custom_objects={
                "learning_rate": config["learning_rate"],
                "batch_size": config["batch_size"],
                "buffer_size": config["buffer_size"],
                "learning_starts": 0,
            }
        )
        # 如果有环境标准化文件，也加载它
        env_norm_path = resume_path.replace('.zip', '_env_norm.pkl')
        if os.path.exists(env_norm_path):
            print(f"Loading environment normalization from {env_norm_path}")
            env = VecNormalize.load(env_norm_path, env)
            env.training = True  # 确保环境仍处于训练模式
            env.norm_reward = True  # 确保奖励标准化被启用

        print("No replay buffer found. Will collect new experience before training.")

        # 收集一些新的经验
        print(f"Collecting {config['warm_start_steps']} warm-up steps...")
        obs = env.reset()
        for i in range(config['warm_start_steps']):
            action = model.policy.predict(obs, deterministic=False)[0]
            next_obs, reward, terminated, info = env.step(action)
            # 这里replay buffer会自动存储经验
            obs = next_obs
            if terminated:
                obs = env.reset()
            if (i + 1) % 100 == 0:
                print(f"Collected {i + 1} steps")

        print(f"Warm-up complete. Buffer size: {model.replay_buffer.size()}")
        model.learning_starts = 0  # 现在可以开始训练了
    else:
        # 创建新模型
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

    callbacks = [
        WandbCallback(),
        CheckpointCallback(
            save_freq=config["checkpoint_freq"],
            save_path=save_path,
            name_prefix="tqc_her"
        ),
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
            log_interval=10,
            reset_num_timesteps=not bool(resume_path)  # 如果是继续训练，不重置步数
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
        if isinstance(env, VecNormalize):
            env.save(os.path.join(save_path, "final_env_norm.pkl"))

    except KeyboardInterrupt:
        print("\nTraining interrupted. Saving checkpoint...")
        interrupted_path = os.path.join(save_path, "interrupted_model.zip")
        model.save(interrupted_path)
        if isinstance(env, VecNormalize):
            env.save(os.path.join(save_path, "interrupted_env_norm.pkl"))
        print(f"Saved interrupt checkpoint to {interrupted_path}")

    except Exception as e:
        print(f"\nError during training: {e}")
        error_path = os.path.join(save_path, "error_model.zip")
        model.save(error_path)
        if isinstance(env, VecNormalize):
            env.save(os.path.join(save_path, "error_env_norm.pkl"))
        print(f"Saved error checkpoint to {error_path}")
        raise

    finally:
        env.close()
        wandb.finish()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=str, help="Path to model to resume training from")
    args = parser.parse_args()

    if args.resume == "latest":
        # 自动查找最新的检查点
        latest = get_latest_checkpoint("tqc_training_results")
        if latest:
            model_path, env_norm_path = latest
            print(f"Found latest checkpoint: {model_path}")
            args.resume = model_path
        else:
            print("No checkpoints found, starting new training")
            args.resume = None

    train(resume_path=args.resume)