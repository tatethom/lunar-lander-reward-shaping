
import gymnasium as gym
from stable_baselines3 import PPO
import numpy as np
import matplotlib.pyplot as plt
import csv
from pathlib import Path

SEEDS = [42, 123, 456]
NUM_EPISODES = 100

MODELS = {
    "Baseline": "baseline",
    "Time Penalty": "time_penalty",
    "Reward Hacking": "reward_hacking",
    "Corrected": "corrected"
}

COLORS = [
    "steelblue",
    "seagreen",
    "indianred",
    "mediumpurple"
]

OUTPUT = Path("results/reproducibility")
OUTPUT.mkdir(parents=True, exist_ok=True)

episode_rows = []
run_results = []
summary_rows = []


def save_csv(filename, rows):

    with open(
        OUTPUT / filename,
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


# Evaluate all 12 trained models

for name, model_type in MODELS.items():

    for training_seed in SEEDS:

        if training_seed == 42:

            path = f"models/ppo_{model_type}"

        else:

            path = (
                "models/reproducibility/"
                f"ppo_{model_type}_seed_{training_seed}"
            )

        print("\n" + "=" * 55)
        print(f"{name} | Training seed {training_seed}")
        print("=" * 55)

        env = gym.make("LunarLander-v3")
        model = PPO.load(path, device="cpu")

        scores = []
        durations = []

        outcomes = {
            "Successful": 0,
            "Failure": 0,
            "Timeout": 0,
            "Other": 0
        }

        for episode in range(NUM_EPISODES):

            eval_seed = 1000 + episode

            obs, info = env.reset(seed=eval_seed)

            done = False
            total_reward = 0
            steps = 0

            while not done:

                action, _ = model.predict(
                    obs,
                    deterministic=True
                )

                obs, reward, terminated, truncated, info = (
                    env.step(action)
                )

                total_reward += reward
                steps += 1

                done = terminated or truncated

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
            durations.append(steps / 50)

            episode_rows.append({
                "Model": name,
                "Training_Seed": training_seed,
                "Evaluation_Seed": eval_seed,
                "Score": total_reward,
                "Steps": steps,
                "Duration_s": steps / 50,
                "Outcome": outcome,
                "Score_200_plus": int(
                    total_reward >= 200
                )
            })

            if (episode + 1) % 25 == 0:

                print(
                    f"Completed {episode + 1}"
                    f"/{NUM_EPISODES}"
                )

        env.close()

        result = {
            "Model": name,
            "Training_Seed": training_seed,
            "Mean_Score": np.mean(scores),
            "Score_SD": np.std(scores),
            "Best_Score": np.max(scores),
            "Worst_Score": np.min(scores),
            "Score_200_Rate": (
                np.mean(np.array(scores) >= 200) * 100
            ),
            "Success_Rate": (
                outcomes["Successful"]
                / NUM_EPISODES * 100
            ),
            "Failure_Rate": (
                outcomes["Failure"]
                / NUM_EPISODES * 100
            ),
            "Timeout_Rate": (
                outcomes["Timeout"]
                / NUM_EPISODES * 100
            ),
            "Other_Rate": (
                outcomes["Other"]
                / NUM_EPISODES * 100
            ),
            "Mean_Duration": np.mean(durations)
        }

        run_results.append(result)

        print(
            f"Average score: "
            f"{result['Mean_Score']:.2f}"
        )

        print(
            f"Successful: "
            f"{result['Success_Rate']:.1f}%"
        )

        print(
            f"Failure: "
            f"{result['Failure_Rate']:.1f}%"
        )

        print(
            f"Timeout: "
            f"{result['Timeout_Rate']:.1f}%"
        )

        print(
            f"Average duration: "
            f"{result['Mean_Duration']:.2f} s"
        )

        # Save progress after each model
        save_csv("all_episodes.csv", episode_rows)
        save_csv("individual_runs.csv", run_results)


# Calculate statistics across training seeds

print("\n" + "=" * 55)
print("FINAL REPRODUCIBILITY RESULTS")
print("=" * 55)

for name in MODELS:

    runs = [
        row for row in run_results
        if row["Model"] == name
    ]

    summary = {"Model": name}

    metrics = [
        "Mean_Score",
        "Score_200_Rate",
        "Success_Rate",
        "Failure_Rate",
        "Timeout_Rate",
        "Other_Rate",
        "Mean_Duration"
    ]

    for metric in metrics:

        values = [r[metric] for r in runs]

        summary[metric] = np.mean(values)

        summary[metric + "_Seed_SD"] = np.std(
            values,
            ddof=1
        )

    summary_rows.append(summary)

    print(f"\n{name}")
    print("-" * 35)

    print(
        f"Mean score: "
        f"{summary['Mean_Score']:.2f} "
        f"+/- {summary['Mean_Score_Seed_SD']:.2f}"
    )

    print(
        f"Success rate: "
        f"{summary['Success_Rate']:.2f}%"
    )

    print(
        f"Failure rate: "
        f"{summary['Failure_Rate']:.2f}%"
    )

    print(
        f"Timeout rate: "
        f"{summary['Timeout_Rate']:.2f}%"
    )

    print(
        f"Scores >= 200: "
        f"{summary['Score_200_Rate']:.2f}%"
    )

    print(
        f"Mean duration: "
        f"{summary['Mean_Duration']:.2f} s"
    )

save_csv("summary.csv", summary_rows)


# Generate six comparison graphs

names = list(MODELS.keys())
x = np.arange(len(names))

fig, axes = plt.subplots(
    2, 3,
    figsize=(19, 11)
)


def metric_graph(
    ax,
    metric,
    title,
    ylabel,
    percentage=False
):

    means = [
        row[metric]
        for row in summary_rows
    ]

    errors = [
        row[metric + "_Seed_SD"]
        for row in summary_rows
    ]

    ax.bar(
        x,
        means,
        yerr=errors,
        capsize=5,
        color=COLORS,
        alpha=0.8
    )

    # Show individual training runs

    for i, name in enumerate(names):

        values = [
            row[metric]
            for row in run_results
            if row["Model"] == name
        ]

        ax.scatter(
            i + np.array([-0.12, 0, 0.12]),
            values,
            color="black",
            s=24,
            zorder=4
        )

    ax.set_xticks(x)

    ax.set_xticklabels(
        names,
        rotation=15,
        ha="right"
    )

    ax.set_title(title)
    ax.set_ylabel(ylabel)

    ax.grid(
        axis="y",
        alpha=0.2
    )

    if percentage:

        ax.set_ylim(
            min(0, min(np.array(means) - errors) - 3),
            max(100, max(np.array(means) + errors) + 3)
        )


# Graph 1: Mean evaluation score

metric_graph(
    axes[0, 0],
    "Mean_Score",
    "Average Evaluation Score",
    "Original Game Reward"
)

axes[0, 0].axhline(
    200,
    color="red",
    linestyle="--",
    label="Target"
)

axes[0, 0].legend()


# Graph 2: Successful termination

metric_graph(
    axes[0, 1],
    "Success_Rate",
    "Successful Termination Rate",
    "Percentage (%)",
    percentage=True
)


# Graph 3: Episode duration

metric_graph(
    axes[0, 2],
    "Mean_Duration",
    "Average Episode Duration",
    "Seconds"
)


# Graph 4: Failure rate

metric_graph(
    axes[1, 0],
    "Failure_Rate",
    "Failure Rate",
    "Percentage (%)",
    percentage=True
)


# Graph 5: Timeout rate

metric_graph(
    axes[1, 1],
    "Timeout_Rate",
    "Timeout Rate",
    "Percentage (%)",
    percentage=True
)


# Graph 6: Score by training seed

for name, color in zip(names, COLORS):

    runs = [
        row for row in run_results
        if row["Model"] == name
    ]

    axes[1, 2].plot(
        range(len(SEEDS)),
        [r["Mean_Score"] for r in runs],
        marker="o",
        linewidth=2,
        color=color,
        label=name
    )

axes[1, 2].set_xticks(
    range(len(SEEDS))
)

axes[1, 2].set_xticklabels(SEEDS)

axes[1, 2].set_title(
    "Performance Across Training Seeds"
)

axes[1, 2].set_xlabel("Training Seed")
axes[1, 2].set_ylabel("Mean Evaluation Score")
axes[1, 2].legend()
axes[1, 2].grid(alpha=0.2)

fig.suptitle(
    "Lunar Lander: Reward Shaping Reproducibility",
    fontsize=20
)

fig.text(
    0.5,
    0.02,
    "12 trained models | 3 training seeds per configuration "
    "| 1,200 evaluation episodes | Error bars: +/- 1 seed SD",
    ha="center",
    fontsize=11
)

plt.tight_layout(
    rect=[0, 0.05, 1, 0.95]
)

plt.savefig(
    OUTPUT / "reproducibility_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

print("\nALL EVALUATIONS COMPLETE")
print(f"Results saved to: {OUTPUT}")

plt.show()
