
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from pathlib import Path

# Create folders for saved models and training logs
Path("models").mkdir(exist_ok=True)
Path("logs").mkdir(exist_ok=True)

# Create the game environment
env = gym.make("LunarLander-v3")
env = Monitor(env, "logs/baseline")

# Create the AI model
model = PPO(
    "MlpPolicy",
    env,
    verbose=1,
    device="cpu",
    tensorboard_log="logs/tensorboard/",
    seed=42
)

# Train the AI
model.learn(total_timesteps=1_000_000)

# Save the trained model
model.save("models/ppo_baseline")

# Close the environment
env.close()

print("Training complete!")
