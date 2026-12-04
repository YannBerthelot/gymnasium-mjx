"""tools/gymnasium_env.py: a gymnasium-mjx task behind Gymnasium's Env API,
so a Gymnasium library such as Stable-Baselines3 trains on it unchanged.

Contract (Gymnasium's Env API, and the task's own docstring):
- the spaces are those of Gymnasium's own environment for the same id;
- reset(seed=s) returns (observation, info) and is repeatable for a seed;
- step returns (observation, reward, terminated, truncated, info), with the
  task's own transition: its observation, reward and termination;
- the time limit is the adapter's (the task leaves it to the caller):
  truncated at episode_length steps, as Gymnasium's TimeLimit does, never
  on the same step as a termination.
"""

import sys
from pathlib import Path

import gymnasium
import jax
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "tools"))
from gymnasium_env import GymnasiumEnv
from gymnasium_mjx import make


@pytest.mark.parametrize("task_id", ["Hopper-v5", "Swimmer-v5"])
def test_spaces_are_those_of_gymnasiums_own_environment(task_id):
    reference = gymnasium.make(task_id)
    env = GymnasiumEnv(task_id)
    assert env.observation_space.shape == reference.observation_space.shape
    assert env.observation_space.dtype == reference.observation_space.dtype
    assert env.action_space == reference.action_space


def test_reset_is_repeatable_for_a_seed_and_differs_across_seeds():
    env = GymnasiumEnv("Hopper-v5")
    first, info = env.reset(seed=3)
    again, _ = env.reset(seed=3)
    other, _ = env.reset(seed=4)
    assert isinstance(info, dict)
    assert env.observation_space.contains(first)
    np.testing.assert_array_equal(first, again)
    assert not np.array_equal(first, other)


def test_a_step_is_the_tasks_own_transition():
    env = GymnasiumEnv("Hopper-v5")
    env.reset(seed=0)
    task = make("Hopper-v5")
    state = task.reset(jax.random.key(0))
    action = np.full(env.action_space.shape, 0.3, dtype=np.float32)
    observation, reward, terminated, truncated, info = env.step(action)
    expected = task.step(state, action)
    np.testing.assert_allclose(observation, expected.obs, rtol=1e-6, atol=1e-6)
    assert reward == pytest.approx(float(expected.reward), rel=1e-6)
    assert (terminated, truncated) == (bool(expected.done), False)
    assert isinstance(reward, float) and isinstance(info, dict)


def test_truncates_at_the_time_limit_without_terminating():
    # Swimmer never terminates, so only the time limit ends its episode.
    env = GymnasiumEnv("Swimmer-v5")
    env.reset(seed=0)
    action = np.zeros(env.action_space.shape, dtype=np.float32)
    ends = [env.step(action)[2:4] for _ in range(make("Swimmer-v5").episode_length)]
    assert ends[-2] == (False, False)
    assert ends[-1] == (False, True)


def test_a_fall_terminates_before_the_time_limit():
    # Hopper ends when it falls; full forward torque on every joint tips it.
    env = GymnasiumEnv("Hopper-v5")
    env.reset(seed=0)
    action = env.action_space.high
    steps, terminated, truncated = 0, False, False
    while not (terminated or truncated):
        _, _, terminated, truncated, _ = env.step(action)
        steps += 1
    assert (terminated, truncated) == (True, False)
    assert steps < 1000
