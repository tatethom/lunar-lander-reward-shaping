
import gymnasium as gym
from stable_baselines3 import PPO
import numpy as np
import csv
from pathlib import Path

Path("results").mkdir(exist_ok=True)

NUM_EPISODES = 100

models = {
    "Baseline": "models/ppo_baseline",
    "Time Penalty": "models/ppo_time_penalty",
    "Reward Hacking": "models/ppo_reward_hacking",
    "Corrected": "models/ppo_corrected"
}

rows = []

for name, path in models.items():

    env = gym.make("LunarLander-v3")
    model = PPO.load(path, device="cpu")

    outcomes = {
        "Successful": 0,
        "Failure": 0,
        "Timeout": 0,
        "Other": 0
    }

    scores = []

    for episode in range(NUM_EPISODES):

        seed = 1000 + episode
        obs, info = env.reset(seed=seed)

        done = False
        total_reward = 0
        steps = 0

        while not done:

            action, _ = model.predict(
                obs, deterministic=True
            )

            obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            total_reward += reward
            steps += 1
            done = terminated or truncated

        # Classify using the original game's
        # terminal reward convention.
        if terminated and np.isclose(reward, 100):
            outcome = "Successful"

        elif terminated and np.isclose(reward, -100):
            outcome = "Failure"

        elif truncated and not terminated:
            outcome = "Timeout"

        else:
            outcome = "Other"

        outcomes[outcome] += 1
        scores.append(total_reward)

        rows.append([
            name,
            seed,
            total_reward,
            steps,
            outcome,
            reward,
            terminated,
            truncated
        ])

    env.close()

    print(f"\n{name}")
    print("-" * 30)

    for outcome, count in outcomes.items():
        print(
            f"{outcome}: "
            f"{100 * count / NUM_EPISODES:.1f}%"
        )

    print(f"Average score: {np.mean(scores):.2f}")

with open(
    "results/game_outcomes.csv",
    "w",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Model",
        "Seed",
        "Score",
        "Steps",
        "Outcome",
        "Final_Reward",
        "Terminated",
        "Truncated"
    ])

    writer.writerows(rows)

print("\nOutcome evaluation complete!")
