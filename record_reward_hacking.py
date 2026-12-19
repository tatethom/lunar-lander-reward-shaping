
import gymnasium as gym
from gymnasium.wrappers import RecordVideo
from stable_baselines3 import PPO

# Create the game environment
env = gym.make(
    "LunarLander-v3",
    render_mode="rgb_array"
)

# Enable video recording
env = RecordVideo(
    env,
    video_folder="videos/reward_hacking",
    episode_trigger=lambda episode: True,
    name_prefix="ppo-reward-hacking"
)

# Load the trained model
model = PPO.load("models/ppo_reward_hacking", device="cpu")

# Record five episodes
for episode in range(5):

    observation, info = env.reset(seed=1000 + episode)
    done = False
    total_reward = 0

    while not done:

        action, _ = model.predict(
            observation, deterministic=True
        )

        observation, reward, terminated, truncated, info = env.step(action)

        total_reward += reward
        done = terminated or truncated

    print(f"Episode {episode + 1}: {total_reward:.2f}")

env.close()

print("Recording complete!")
