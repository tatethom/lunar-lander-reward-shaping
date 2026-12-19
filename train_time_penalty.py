
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from pathlib import Path
from reward_wrapper import TimePenaltyWrapper

Path("models").mkdir(exist_ok=True)
Path("logs").mkdir(exist_ok=True)

# Create the original game
env = gym.make("LunarLander-v3")

# Apply our custom reward wrapper
env = TimePenaltyWrapper(env, penalty=0.05)

# Record training statistics
env = Monitor(env, "logs/time_penalty")

# Create a new AI model
model = PPO(
    "MlpPolicy",
    env,
    verbose=1,
    device="cpu",
    tensorboard_log="logs/tensorboard/",
    seed=42
)

# Train from scratch
model.learn(
    total_timesteps=1_000_000,
    tb_log_name="TimePenalty"
)

# Save separately from the baseline
model.save("models/ppo_time_penalty")

env.close()

print("Time penalty training complete!")
