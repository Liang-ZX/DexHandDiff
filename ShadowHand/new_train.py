import gymnasium as gym
from stable_baselines3 import DDPG, HerReplayBuffer
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.callbacks import BaseCallback
import numpy as np
import torch
import wandb
from typing import Dict


class WandbCallback(BaseCallback):
    def __init__(self, eval_env, check_freq: int = 1000):
        super().__init__()
        self.check_freq = check_freq
        self.eval_env = eval_env

    def _on_step(self) -> bool:
        # Log losses every step
        if len(self.model.logger.name_to_value) > 0:
            wandb.log({
                "actor_loss": self.model.logger.name_to_value.get("train/actor_loss", 0),
                "critic_loss": self.model.logger.name_to_value.get("train/critic_loss", 0),
                "global_step": self.num_timesteps,
            })

        # Evaluate and log success rate periodically
        if self.n_calls % self.check_freq == 0:
            success_rates = []
            for _ in range(10):  # Evaluate over 10 episodes
                obs = self.eval_env.reset()[0]
                done = False
                while not done:
                    action, _ = self.model.predict(obs, deterministic=True)
                    obs, reward, terminated, truncated, _ = self.eval_env.step(action)
                    done = terminated or truncated
                # In sparse reward setting, reward of 0 means success
                success = (reward == 0)
                success_rates.append(float(success))

            mean_success_rate = np.mean(success_rates)
            wandb.log({
                "success_rate": mean_success_rate,
                "global_step": self.num_timesteps,
            })

        return True


def main():
    # Initialize wandb
    wandb.init(
        project="hand-block-manipulation",
        config={
            "env_id": "HandManipulateBlock-v1",
            "total_timesteps": 2_000_000,
            "learning_rate": 1e-3,
            "batch_size": 256,
            "gamma": 0.95,
            "buffer_size": 1_000_000,
            "n_sampled_goal": 4,
            "max_episode_steps": 100,
        }
    )

    # Create environments - one for training, one for eval
    env = gym.make('HandManipulateBlock-v1', max_episode_steps=100)
    eval_env = gym.make('HandManipulateBlock-v1', max_episode_steps=100)

    # Action noise for exploration
    n_actions = env.action_space.shape[-1]
    action_noise = NormalActionNoise(mean=np.zeros(n_actions), sigma=0.2 * np.ones(n_actions))

    # Initialize DDPG with HER
    model = DDPG(
        "MultiInputPolicy",
        env,
        replay_buffer_class=HerReplayBuffer,
        replay_buffer_kwargs=dict(
            n_sampled_goal=4,
            goal_selection_strategy='future',
            # env=env,  # Need to pass env explicitly in 2.0
        ),
        learning_rate=1e-3,
        gamma=0.95,
        batch_size=256,
        action_noise=action_noise,
        policy_kwargs=dict(
            net_arch=dict(pi=[256, 256, 256], qf=[256, 256, 256])
        ),
        device='cuda' if torch.cuda.is_available() else 'cpu',
        verbose=1
    )

    # Create callback for wandb logging
    wandb_callback = WandbCallback(eval_env=eval_env, check_freq=1000)

    # Train with wandb logging
    try:
        model.learn(
            total_timesteps=1_000_000,
            callback=wandb_callback,
            progress_bar=True
        )
    except KeyboardInterrupt:
        print("Training interrupted. Saving model...")
    finally:
        # Save the model
        model.save("ddpg_hand_block")
        wandb.finish()


if __name__ == "__main__":
    main()