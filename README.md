# Lunar Lander: Reward Shaping with Reinforcement Learning

**Tate Thomas | Independent engineering project | December 2026**

An experimental study of how reward design changes the behavior of AI agents in Gymnasium's LunarLander-v3 game. Four reward configurations were trained with Proximal Policy Optimization (PPO) across three independent training seeds, then evaluated with the same original game reward and 100 test scenarios per trained model.

[Watch the four-way comparison](videos/comparison/comparison_episode_0_fixed.mp4) (evaluation seed 1000; training seed 42).

![Four-way demonstration preview](videos/comparison/comparison_episode_0_fixed_preview.png)

[Read the full technical report (PDF)](docs/Tate_Thomas_Lunar_Lander_Technical_Report.pdf)

## Results

**12 models · 12,017,664 training steps · 1,200 evaluation episodes**

| Reward configuration | Mean score ± seed SD | Game-defined success | Failure | Timeout | Mean episode duration |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 172.75 ± 11.56 | 74.00% | 18.00% | 8.00% | 7.78 s |
| Time penalty | 204.12 ± 71.18 | 84.00% | 14.67% | 1.33% | 6.40 s |
| Survival bonus (reward hacking) | 43.59 ± 75.96 | 33.00% | 21.67% | 45.33% | 14.21 s |
| Potential-based shaping | **250.77 ± 18.91** | **95.67%** | **3.33%** | **1.00%** | **6.17 s** |

The corrected model improved mean score by 45.2%, reduced failures by 81.5%, and achieved 287 successful game terminations out of 300 evaluation episodes. It had the highest mean score for every tested training seed. The flawed survival bonus encouraged hovering, avoiding the landing zone, and moving after touchdown, illustrating reward hacking. For seed 456, the flawed model timed out in 82% of episodes.

![Reproducibility comparison across three training seeds](results/reproducibility/reproducibility_comparison.png)

## Experimental design

The four configurations differ only in the training reward:

- **Baseline:** original game reward.
- **Time penalty:** subtract 0.05 per step.
- **Survival bonus:** add 1.0 per step, deliberately creating an incentive to prolong gameplay.
- **Corrected:** original reward plus a discounted potential difference, with discount factor 0.99 and bounded potential scale 10. The potential is 10/(1 + norm of the first six game observations), and is zeroed at true terminal states. Time-limit truncations retain the potential for bootstrapping.

Each PPO model uses the MlpPolicy, a learning rate of 0.0003, and 1,000,000 requested steps (1,001,472 actual steps). Training seeds are 42, 123 and 456; all models are evaluated deterministically on evaluation seeds 1000–1099. Evaluation uses the unwrapped environment, not the training rewards. Game outcome uses the terminal reward convention (+100 success, −100 failure; truncation without termination is timeout). This is a simulation-based learning exercise, not a real-world flight controller.

## Reproduce the experiment

Original environment: Windows, Python 3.11.9, Stable-Baselines3 2.9.2, Gymnasium 1.4.0, PyTorch 2.16.0+cpu, NumPy 2.4.6 (recorded in the saved model metadata). Install compatible packages in a virtual environment; the requirements file records known versions and ranges for other dependencies.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip swig
python -m pip install -r requirements.txt
```

Run from the repository root. To train the initial four models from scratch, run the following (these scripts overwrite their corresponding output model if it exists):

```powershell
python train.py
python train_time_penalty.py
python train_reward_hacking.py
python train_corrected.py
python train_multiple_seeds.py
```

The last script trains the remaining eight models and skips already saved runs. To test trained models and regenerate the evaluation data:

```powershell
python evaluate_multiple_seeds.py
```

To reproduce the demonstration from the individual recordings, run the four recording scripts and then:

```powershell
python record.py
python record_time_penalty.py
python record_reward_hacking.py
python record_corrected.py
python create_comparison_video.py --episode 0
```

## Repository guide

- `reward_wrapper.py`: custom reward functions.
- `train*.py`: single-seed and multi-seed training scripts.
- `evaluate*.py`, `compare_models.py`: evaluation and outcomes.
- `results/reproducibility/all_episodes.csv`: all 1,200 episode records.
- `results/reproducibility/individual_runs.csv`: all 12 model results.
- `results/reproducibility/summary.csv`: aggregated results across training seeds.
- `logs/*.monitor.csv`, `logs/reproducibility/*.monitor.csv`: original training episode logs.
- `videos/comparison/`: selected synchronized demonstration and preview.

## Limitations

There are only three independent training seeds per configuration. Shared evaluation seeds make paired comparisons possible but do not establish generalization to every scenario. A game-defined successful termination is not an independent measurement of landing location or physical flight quality. Error bars show sample standard deviation across training seeds, not confidence intervals. The corrected model was not the shortest-duration model for every seed. Reward shaping can affect finite-budget learning but is not guaranteed to improve every training run.

## Acknowledgments

Inspired by Hari (@harixganesh), *Training an AI to land a rocket with reward shaping: how it works and how to build it*. Built using the existing Gymnasium Lunar Lander environment, Stable-Baselines3, PyTorch, NumPy, Matplotlib, TensorBoard, and MoviePy. ChatGPT assisted with implementation and analysis.
