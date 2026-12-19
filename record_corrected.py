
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
    video_folder="videos/corrected",
    episode_trigger=lambda episode: True,
    name_prefix="ppo-corrected"
)

# Load the corrected AI
model = PPO.load(
    "models/ppo_corrected",
    device="cpu"
)

# Record five episodes
for episode in range(5):

    observation, info = env.reset(
        seed=1000 + episode
    )

    done = False
    total_reward = 0
    steps = 0

    while not done:

        action, _ = model.predict(
            observation,
            deterministic=True
        )

        observation, reward, terminated, truncated, info = (
            env.step(action)
        )

        total_reward += reward
        steps += 1
        done = terminated or truncated

    print(
        f"Episode {episode + 1}: "
        f"Score = {total_reward:.2f}, "
        f"Duration = {steps / 50:.2f} s"
    )

env.close()

print("Corrected model recording complete!")
