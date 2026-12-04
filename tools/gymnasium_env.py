"""A gymnasium-mjx task behind Gymnasium's Env API, one environment at a time.

For checks with Gymnasium libraries such as Stable-Baselines3, which train
on a gymnasium.Env: SB3 then trains on gymnasium-mjx's physics (MJX or
MuJoCo Warp) unchanged. It steps one environment per call, so it is not
fast; for speed, use the task's own reset and step under jit and vmap.

reset(seed=s) draws the task's reset with jax.random.key(s); without a seed
it draws from a key split off the last one. The time limit is applied here,
as Gymnasium's TimeLimit wrapper does: truncated after the task's
episode_length steps, unless the step terminated.

    from gymnasium_env import GymnasiumEnv
    env = GymnasiumEnv("Hopper-v5", physics="warp")
"""

from typing import Any

import gymnasium
import jax
import numpy as np

from gymnasium_mjx import make


class GymnasiumEnv(gymnasium.Env):
    def __init__(self, task_id: str, physics: str = "jax", **kwargs: Any):
        self.task = make(task_id, physics=physics, **kwargs)
        low, high = (np.asarray(bound) for bound in self.task.action_bounds)
        self.action_space = gymnasium.spaces.Box(low, high, dtype=np.float32)
        # Gymnasium's MuJoCo tasks observe in float64.
        self.observation_space = gymnasium.spaces.Box(
            -np.inf, np.inf, (self.task.observation_size,), dtype=np.float64
        )
        self._reset = jax.jit(self.task.reset)
        self._step = jax.jit(self.task.step)
        self._key = jax.random.key(0)
        self._state = None
        self._steps = 0

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed, options=options)
        if seed is not None:
            self._key = jax.random.key(seed)
            key = self._key
        else:
            self._key, key = jax.random.split(self._key)
        self._state = self._reset(key)
        self._steps = 0
        return np.asarray(self._state.obs, dtype=np.float64), {}

    def step(self, action):
        self._state = self._step(self._state, np.asarray(action, dtype=np.float32))
        self._steps += 1
        terminated = bool(self._state.done)
        truncated = not terminated and self._steps >= self.task.episode_length
        observation = np.asarray(self._state.obs, dtype=np.float64)
        return observation, float(self._state.reward), terminated, truncated, {}
