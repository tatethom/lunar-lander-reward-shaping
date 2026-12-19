
import gymnasium as gym

# Create the game environment
env = gym.make("LunarLander-v3", render_mode="human")

# Run five attempts
for episode in range(5):

    observation, info = env.reset()
    done = False
    total_reward = 0

    while not done:

        # Choose a random game action
        action = env.action_space.sample()

        # Advance the game by one step
        observation, reward, terminated, truncated, info = env.step(action)

        total_reward += reward
        done = terminated or truncated

    print(f"Episode {episode + 1}: Score = {total_reward:.2f}")

env.close()
