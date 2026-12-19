
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from pathlib import Path
from reward_wrapper import CorrectedRewardWrapper

Path("models").mkdir(exist_ok=True)
Path("logs").mkdir(exist_ok=True)

env = gym.make("LunarLander-v3")

# Apply potential-based reward shaping
env = CorrectedRewardWrapper(
    env,
    gamma=0.99,
    scale=10.0
)

env = Monitor(env, "logs/corrected")

model = PPO(
    "MlpPolicy",
    env,
    verbose=1,
    device="cpu",
    gamma=0.99,
    tensorboard_log="logs/tensorboard/",
    seed=42
)

model.learn(
    total_timesteps=1_000_000,
    tb_log_name="CorrectedReward"
)

model.save("models/ppo_corrected")

env.close()

print("Corrected reward training complete!")
