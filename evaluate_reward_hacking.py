
import gymnasium as gym
from stable_baselines3 import PPO
import numpy as np

# Create the game environment with graphics
env = gym.make("LunarLander-v3", render_mode="human")

# Load the trained AI
model = PPO.load("models/ppo_reward_hacking", device="cpu")

scores = []

# Watch five episodes
for episode in range(5):

    observation, info = env.reset(seed=1000 + episode)
    done = False
    total_reward = 0

    while not done:

        # Ask the trained AI to choose an action
        action, _ = model.predict(
            observation, deterministic=True
        )

        observation, reward, terminated, truncated, info = env.step(action)

        total_reward += reward
        done = terminated or truncated

    scores.append(total_reward)

    print(f"Episode {episode + 1}: Score = {total_reward:.2f}")

env.close()

print("\nEvaluation Results")
print(f"Average score: {np.mean(scores):.2f}")
print(f"Best score: {np.max(scores):.2f}")
print(f"Worst score: {np.min(scores):.2f}")
print(f"Standard deviation: {np.std(scores):.2f}")
