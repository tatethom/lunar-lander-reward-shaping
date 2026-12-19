
import gymnasium as gym
from stable_baselines3 import PPO
import numpy as np
import matplotlib.pyplot as plt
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

results = {}
all_rows = []

for name, path in models.items():

    print(f"\nEvaluating {name}...")

    env = gym.make("LunarLander-v3")
    model = PPO.load(path, device="cpu")

    scores = []
    lengths = []

    for episode in range(NUM_EPISODES):

        seed = 1000 + episode
        observation, info = env.reset(seed=seed)

        done = False
        total_reward = 0
        steps = 0

        while not done:

            action, _ = model.predict(
                observation, deterministic=True
            )

            observation, reward, terminated, truncated, info = (
                env.step(action)
            )

            total_reward += reward
            steps += 1
            done = terminated or truncated

        scores.append(total_reward)
        lengths.append(steps)

        all_rows.append([
            name, seed, total_reward,
            steps, steps / 50,
            int(total_reward >= 200)
        ])

        if (episode + 1) % 10 == 0:
            print(f"Completed {episode + 1}/100")

    env.close()

    results[name] = {
        "scores": scores,
        "lengths": lengths,
        "mean": np.mean(scores),
        "std": np.std(scores),
        "success": np.mean(np.array(scores) >= 200) * 100,
        "duration": np.mean(lengths) / 50
    }

    print(f"\n{name} Results")
    print(f"Average score: {np.mean(scores):.2f}")
    print(f"Standard deviation: {np.std(scores):.2f}")
    print(f"Best score: {np.max(scores):.2f}")
    print(f"Worst score: {np.min(scores):.2f}")
    print(f"Scores >= 200: {results[name]['success']:.1f}%")
    print(f"Average duration: {results[name]['duration']:.2f} s")


# Save experimental data
with open("results/model_comparison_4_models.csv", "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "Model", "Seed", "Score",
        "Frames", "Duration_s", "Score_200_plus"
    ])

    writer.writerows(all_rows)


# Generate comparison graphs
names = list(results.keys())
colors = ["steelblue", "seagreen", "indianred", "mediumpurple"]

fig, axes = plt.subplots(2, 2, figsize=(12, 9))

# Graph 1: Average score
axes[0, 0].bar(
    names,
    [results[n]["mean"] for n in names],
    color=colors
)

axes[0, 0].axhline(
    200, color="red", linestyle="--", label="Target"
)

axes[0, 0].set_title("Average Evaluation Score")
axes[0, 0].set_ylabel("Original Game Reward")
axes[0, 0].legend()

# Graph 2: Score threshold rate
axes[0, 1].bar(
    names,
    [results[n]["success"] for n in names],
    color=colors
)

axes[0, 1].set_title("Episodes Scoring 200+")
axes[0, 1].set_ylabel("Percentage (%)")
axes[0, 1].set_ylim(0, 100)

# Graph 3: Average duration
axes[1, 0].bar(
    names,
    [results[n]["duration"] for n in names],
    color=colors
)

axes[1, 0].set_title("Average Episode Duration")
axes[1, 0].set_ylabel("Seconds")

# Graph 4: Score distribution
for name, color in zip(names, colors):

    axes[1, 1].hist(
        results[name]["scores"],
        bins=np.linspace(
            min(row[2] for row in all_rows),
            max(row[2] for row in all_rows),
            21
        ),
        alpha=0.5,
        label=name,
        color=color
    )

axes[1, 1].set_title("Score Distribution")
axes[1, 1].set_xlabel("Original Game Reward")
axes[1, 1].set_ylabel("Frequency")
axes[1, 1].legend()

fig.suptitle(
    "Lunar Lander: Reward Shaping Experiment",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    "results/model_comparison_4_models.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nComparison complete!")
