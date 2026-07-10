import os
import gymnasium as gym
import torch
import numpy as np

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.utils import set_random_seed


# ============================
# Configuration
# ============================
ENV_ID = "CarRacing-v3"
TOTAL_TIMESTEPS = 500_000
SEED = 42

MODELS_DIR = "models"
LOGS_DIR = "logs"


# ============================
# Directory Setup
# ============================
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)


# ============================
# Reward Wrapper (FIX)
# ============================
class RewardWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.prev_pos = None
        self.no_progress_steps = 0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.prev_pos = None
        self.no_progress_steps = 0
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        # Try to get position info (not always available)
        pos = None
        if "position" in info:
            pos = np.array(info["position"])

        # -----------------------------
        # 🚫 Penalize no movement
        # -----------------------------
        if pos is not None and self.prev_pos is not None:
            dist = np.linalg.norm(pos - self.prev_pos)

            if dist < 0.01:
                self.no_progress_steps += 1
                reward -= 0.1
            else:
                self.no_progress_steps = 0

        # -----------------------------
        # 🚫 Penalize spinning behavior
        # -----------------------------
        steering = action[0]
        gas = action[1]

        if abs(steering) > 0.8 and gas < 0.2:
            reward -= 0.2

        # -----------------------------
        # 🚫 Penalize being stuck long
        # -----------------------------
        if self.no_progress_steps > 50:
            reward -= 1.0

        # -----------------------------
        # ✅ Encourage forward motion
        # -----------------------------
        reward += 0.05 * gas

        # -----------------------------
        # 🚫 Penalize excessive steering
        # -----------------------------
        reward -= 0.02 * abs(steering)

        self.prev_pos = pos

        return obs, reward, terminated, truncated, info


# ===========================
# Environment Factory
# ===========================
def make_env(seed: int = 0):
    def _init():
        env = gym.make(ENV_ID, continuous=True)
        env = RewardWrapper(env)  # ✅ Apply reward shaping
        env = Monitor(env)
        env.reset(seed=seed)
        return env
    return _init


# ============================
# Main Training Logic
# ============================
def main():
    set_random_seed(SEED)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Vectorized environment
    env = DummyVecEnv([make_env(SEED + i) for i in range(4)])

    # PPO model (tuned)
    model = PPO(
        policy="CnnPolicy",
        env=env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=5,
        gamma=0.995,          # ⬆ more long-term focus
        gae_lambda=0.95,
        clip_range=0.15,
        ent_coef=0.01,        # ⬇ less randomness
        vf_coef=0.5,
        max_grad_norm=0.5,
        verbose=1,
        tensorboard_log=LOGS_DIR,
        device=device
    )

    # Checkpoint callback
    checkpoint_callback = CheckpointCallback(
        save_freq=50_000,
        save_path=MODELS_DIR,
        name_prefix="ppo_carracing"
    )

    try:
        model.learn(
            total_timesteps=TOTAL_TIMESTEPS,
            callback=checkpoint_callback,
            log_interval=1
        )
    finally:
        env.close()

    # Save final model
    model.save(os.path.join(MODELS_DIR, "ppo_carracing_500k_v3"))


if __name__ == "__main__":
    main()