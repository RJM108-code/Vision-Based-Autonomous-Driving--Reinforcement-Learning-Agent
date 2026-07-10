import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO

# Fix numpy compatibility (keep this)
np.core.numeric = np.core

MODEL_PATH = "models/ppo_carracing_500k_v3"


# ============================
# SAME Reward Wrapper (IMPORTANT)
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

        pos = None
        if "position" in info:
            pos = np.array(info["position"])

        if pos is not None and self.prev_pos is not None:
            dist = np.linalg.norm(pos - self.prev_pos)
            if dist < 0.01:
                self.no_progress_steps += 1
            else:
                self.no_progress_steps = 0

        self.prev_pos = pos

        return obs, reward, terminated, truncated, info


# ============================
# Environment
# ============================
env = gym.make("CarRacing-v3", render_mode="human", continuous=True)
env = RewardWrapper(env) 

model = PPO.load(MODEL_PATH, device="cpu", print_system_info=True)

obs, _ = env.reset()

while True:
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, done, truncated, _ = env.step(action)

    if done or truncated:
        obs, _ = env.reset()