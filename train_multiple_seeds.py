
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from pathlib import Path
import time

from reward_wrapper import (
    TimePenaltyWrapper,
    SurvivalBonusWrapper,
    CorrectedRewardWrapper
)

SEEDS = [123, 456]
TOTAL_TIMESTEPS = 1_000_000

MODELS = [
    "baseline",
    "time_penalty",
    "reward_hacking",
    "corrected"
]

Path("models/reproducibility").mkdir(
    parents=True, exist_ok=True
)

Path("logs/reproducibility").mkdir(
    parents=True, exist_ok=True
)


def create_environment(model_type):

    env = gym.make("LunarLander-v3")

    if model_type == "time_penalty":
        env = TimePenaltyWrapper(env, penalty=0.05)

    elif model_type == "reward_hacking":
        env = SurvivalBonusWrapper(env, bonus=1.0)

    elif model_type == "corrected":
        env = CorrectedRewardWrapper(
            env,
            gamma=0.99,
            scale=10.0
        )

    return env


start_time = time.time()
completed = 0
total_runs = len(SEEDS) * len(MODELS)

for seed in SEEDS:

    for model_type in MODELS:

        run_name = f"{model_type}_seed_{seed}"

        model_path = (
            f"models/reproducibility/ppo_{run_name}"
        )

        # Skip previously completed training runs
        if Path(model_path + ".zip").exists():

            completed += 1
            print(f"Skipping completed run: {run_name}")
            continue

        print("\n" + "=" * 60)
        print(f"Training: {run_name}")
        print(f"Run {completed + 1}/{total_runs}")
        print("=" * 60)

        run_start = time.time()

        env = create_environment(model_type)

        env = Monitor(
            env,
            f"logs/reproducibility/{run_name}"
        )

        model = PPO(
            "MlpPolicy",
            env,
            verbose=1,
            device="cpu",
            gamma=0.99,
            learning_rate=0.0003,
            seed=seed,
            tensorboard_log="logs/tensorboard/"
        )

        model.learn(
            total_timesteps=TOTAL_TIMESTEPS,
            tb_log_name=run_name
        )

        model.save(model_path)
        env.close()

        completed += 1

        elapsed = (time.time() - run_start) / 60

        print(f"\nCompleted: {run_name}")
        print(f"Training time: {elapsed:.2f} minutes")
        print(f"Progress: {completed}/{total_runs}")

total_time = (time.time() - start_time) / 60

print("\n" + "=" * 60)
print("ALL TRAINING RUNS COMPLETE")
print(f"Total elapsed time: {total_time:.2f} minutes")
print("=" * 60)
