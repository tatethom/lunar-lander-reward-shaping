
import gymnasium as gym


class TimePenaltyWrapper(gym.Wrapper):

    def __init__(self, env, penalty=0.05):
        super().__init__(env)
        self.penalty = penalty

    def step(self, action):

        observation, reward, terminated, truncated, info = (
            self.env.step(action)
        )

        # Apply the custom reward
        modified_reward = reward - self.penalty

        # Preserve the original reward for reference
        info["original_reward"] = reward

        return (
            observation,
            modified_reward,
            terminated,
            truncated,
            info
        )

class SurvivalBonusWrapper(gym.Wrapper):

    def __init__(self, env, bonus=1.0):
        super().__init__(env)
        self.bonus = bonus

    def step(self, action):

        observation, reward, terminated, truncated, info = (
            self.env.step(action)
        )

        # Deliberately flawed game reward
        modified_reward = reward + self.bonus

        info["original_reward"] = reward

        return (
            observation,
            modified_reward,
            terminated,
            truncated,
            info
        )

class CorrectedRewardWrapper(gym.Wrapper):

    def __init__(self, env, gamma=0.99, scale=10.0):
        super().__init__(env)

        self.gamma = gamma
        self.scale = scale
        self.previous_potential = 0.0

    def potential(self, observation):

        # Bounded potential based on the game's score features
        import numpy as np

        state_quality = 1.0 / (
            1.0 + np.linalg.norm(observation[:6])
        )

        return self.scale * state_quality

    def reset(self, **kwargs):

        observation, info = self.env.reset(**kwargs)

        self.previous_potential = self.potential(
            observation
        )

        return observation, info

    def step(self, action):

        observation, reward, terminated, truncated, info = (
            self.env.step(action)
        )

        current_potential = self.potential(observation)

        # Set terminal potential to zero
        if terminated:
            current_potential = 0.0

        shaping_reward = (
            self.gamma * current_potential
            - self.previous_potential
        )

        modified_reward = reward + shaping_reward

        self.previous_potential = current_potential

        info["original_reward"] = reward
        info["shaping_reward"] = shaping_reward

        return (
            observation,
            modified_reward,
            terminated,
            truncated,
            info
        )
