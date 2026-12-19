
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from pathlib import Path
from reward_wrapper import SurvivalBonusWrapper

Path("models").mkdir(exist_ok=True)
Path("logs").mkdir(exist_ok=True)

env = gym.make("LunarLander-v3")

# Apply the deliberately flawed reward
env = SurvivalBonusWrapper(env, bonus=1.0)

env = Monitor(env, "logs/reward_hacking")

model = PPO(
    "MlpPolicy",
    env,
    verbose=1,
    device="cpu",
    tensorboard_log="logs/tensorboard/",
    seed=42
)

model.learn(
    total_timesteps=1_000_000,
    tb_log_name="RewardHacking"
)

model.save("models/ppo_reward_hacking")

env.close()

print("Reward hacking training complete!")
