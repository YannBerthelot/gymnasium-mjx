# gymnasium-mjx

Gymnasium's v5 MuJoCo tasks, unchanged, stepped in JAX. A plug-in
replacement for `gymnasium.make("Hopper-v5")` when the agent is in JAX: the
environments and the agent compile into one program on the GPU, and
thousands of environments step at once, on MJX's JAX physics or on
[MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp).

- **The same tasks.** Gymnasium's model files, byte for byte, and its task
  code, translated line by line: same observations, rewards, terminations,
  resets and time limits, so returns compare with published Gymnasium
  results.
- **Checked against Gymnasium.** One step from Gymnasium's own states gives
  its values to 1e-8, and the same agent learns the same on both sides
  (below).
- **Fast at scale.** On one GPU, MuJoCo Warp steps 4,096 environments 27
  to 84 times faster than Gymnasium's fastest vector mode (below).

This is not a Farama Foundation project. The model files are Gymnasium's,
under its MIT licence (`LICENSES/Gymnasium.txt`).

## Speed

Environment steps per second under random actions, ended episodes reset,
compilation excluded. Gymnasium runs C MuJoCo on the CPU in its best vector
mode (one process, or one per environment); gymnasium-mjx runs a jitted,
vmapped step on the GPU.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/YannBerthelot/gymnasium-mjx/main/docs/speed-dark.png">
  <img alt="Steps per second against the number of environments: MuJoCo Warp and MJX on a GPU overtake Gymnasium on a CPU from a few hundred environments" src="https://raw.githubusercontent.com/YannBerthelot/gymnasium-mjx/main/docs/speed-light.png">
</picture>

Best rate of each side, environment steps per second, and its speed-up
over Gymnasium's best:

| Task | Gymnasium (CPU) | MJX (GPU) | MuJoCo Warp (GPU) |
|---|---|---|---|
| InvertedPendulum-v5 | 46,337 | 601,697 (13.0x) | 2,535,716 (55x) |
| InvertedDoublePendulum-v5 | 26,380 | 292,563 (11.1x) | 909,187 (34x) |
| Reacher-v5 | 29,606 | 231,103 (7.8x) | 1,757,353 (59x) |
| Swimmer-v5 | 18,215 | 107,549 (5.9x) | 879,913 (48x) |
| HalfCheetah-v5 | 18,806 | 168,248 (8.9x) | 1,572,079 (84x) |
| Hopper-v5 | 16,150 | 75,693 (4.7x) | 693,010 (43x) |
| Walker2d-v5 | 18,333 | 51,511 (2.8x) | 599,580 (33x) |
| Pusher-v5 | 20,305 | 195,507 (9.6x) | 1,180,486 (58x) |
| Ant-v5 | 10,591 | 26,867 (2.5x) | 343,577 (32x) |
| Humanoid-v5 | 9,878 | 11,320 (1.1x) | 301,543 (31x) |
| HumanoidStandup-v5 | 9,213 | 8,721 (0.9x) | 252,831 (27x) |

Measured with `tools/speed.py`: gymnasium-mjx on one NVIDIA L40S,
Gymnasium on the same host's two AMD EPYC 9454 (192 cores, shared with
other jobs), in one process up to 256 environments or one process each up
to 64. MuJoCo 3.15, warp-lang 1.17, JAX 0.12; one timed run of 300 steps
per environment for each point.

With one or a few environments C MuJoCo is faster. MuJoCo Warp overtakes it
between 16 and 256 environments depending on the task, MJX around 256 on
the light tasks; on Humanoid and HumanoidStandup MJX only draws level at
4,096, so use MuJoCo Warp there. MuJoCo Warp also compiles faster: 1 to 26
seconds per batch size, against 5 to 78 for MJX.

## How close to Gymnasium

Gymnasium itself, on MuJoCo's C library, is the reference. Each check runs
in the test suite or in a tool in `tools/`:

| Check | Result |
|---|---|
| One step from 100 of Gymnasium's states, every task, float64 | observation, reward and termination within 1e-8 (largest gap 1.5e-10) |
| The same, float32, MJX and MuJoCo Warp | within 1e-3 (largest gap 1.4e-4; Humanoid's forces of thousands within 9e-4 of their size) |
| Contacts of every geometry pair the tasks touch | C MuJoCo's to 1e-12 (Pusher's capsule on a cylinder: to C's solver convergence, 2e-7) |
| One step from 10 states where Pusher's gripper touches the object, float64 | within 1e-8 (largest gap 1.2e-9) |
| 40-step episodes, the four contact-free tasks | Gymnasium's trajectory within 1e-9 |
| Reset | Gymnasium's first observation; the initial-state distribution's bounds and moments |
| The same trained SAC policy, 100 episodes a side | mean return equivalent within ±2% (HalfCheetah, Swimmer, Walker2d, Hopper) |
| SAC (Ajax's) trained from scratch, 1M steps, same settings and seeds | the same final return within noise (HalfCheetah, Hopper, Swimmer) |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/YannBerthelot/gymnasium-mjx/main/docs/curves-dark.png">
  <img alt="SAC learning curves on Gymnasium and gymnasium-mjx: HalfCheetah, Hopper and Swimmer overlap" src="https://raw.githubusercontent.com/YannBerthelot/gymnasium-mjx/main/docs/curves-light.png">
</picture>

Details, the learning-curve table and how to rerun each check:
[docs/checks.md](docs/checks.md). Where MJX and MuJoCo Warp still depart
from C MuJoCo, and what the package does about it:
[docs/differences.md](docs/differences.md).

## Install

```bash
pip install gymnasium-mjx                 # jax, mujoco and mujoco-mjx only
pip install "gymnasium-mjx[playground]"   # and the mujoco_playground adapter
pip install "gymnasium-mjx[warp]"         # and MuJoCo Warp, on an NVIDIA GPU
```

Python 3.12 or newer, MuJoCo 3.7 to 3.15 or 4.0.1 (3.14 or newer for Ant
and the Humanoids on MuJoCo Warp). Pusher's contacts differ between C MuJoCo
3 and 4, so compare its results within one major version.

## Use it as Gymnasium

The same task ids and keyword arguments as `gymnasium.make`. The state is
passed in and returned, as JAX needs:

```python
# doc: skip (two columns side by side)
# Gymnasium                                   # gymnasium-mjx
env = gymnasium.make("Hopper-v5")             task = gymnasium_mjx.make("Hopper-v5")
obs, info = env.reset(seed=0)                 state = task.reset(jax.random.key(0))
obs, reward, terminated, truncated, info = \  state = task.step(state, action)
    env.step(action)                          # state.obs, state.reward, state.done
```

`state.done` is the termination; the time limit, `task.episode_length`, is
the caller's to apply, as Gymnasium's `TimeLimit` wrapper does. Many
environments at once are a `vmap`, and the whole step can be jitted:

```python
import jax
import gymnasium_mjx

task = gymnasium_mjx.make("Hopper-v5")
states = jax.vmap(task.reset)(jax.random.split(jax.random.key(0), 4096))
actions = jax.numpy.zeros((4096, task.action_size))
states = jax.jit(jax.vmap(task.step))(states, actions)
```

To step on MuJoCo Warp instead of MJX's JAX physics, on an NVIDIA GPU with
the `warp` extra, pass `physics`; the rest of the code is unchanged:

```python
# doc: skip (needs an NVIDIA GPU)
task = gymnasium_mjx.make("Hopper-v5", physics="warp")
```

MuJoCo Warp computes in float32 only; MJX's JAX physics runs in float32 or
float64, on any JAX device.

## Training agents

Any JAX agent can drive the tasks through `reset` and `step`, as above, and
the `playground` extra's `PlaygroundTask` wraps a task in MuJoCo
Playground's environment interface for code written against it.

As one example, [Ajax](https://github.com/YannBerthelot/Ajax) (by the same
author) takes the tasks by name (`"mujoco:<id>"`), on MJX or MuJoCo Warp,
and compiles the environments, the agent and every run into one program.
Here PPO collects from 16 environments per run, for 10 seeds of each of 3
learning rates: 30 runs in one call.

```python
# doc: skip (needs Ajax: pip install "ajax-rl[gymnasium-mjx]")
from ajax import PPO

agent = PPO("mujoco:Hopper-v5", n_envs=16, n_steps=64)
state, evaluations = agent.train(
    seed=list(range(10)),
    n_timesteps=1_000_000,
    sweep={"actor_learning_rate": [1e-4, 3e-4, 1e-3]},
)
for configuration, returns in agent.by_configuration(evaluations.returns):
    print(configuration, returns[:, -1].mean())  # mean final return over seeds
```

## Tasks

| Id | Contacts | Id | Contacts |
|---|---|---|---|
| InvertedPendulum-v5 | no | Hopper-v5 | yes |
| InvertedDoublePendulum-v5 | no | Walker2d-v5 | yes |
| Reacher-v5 | no | Pusher-v5 | yes |
| Swimmer-v5 | no | Ant-v5 | yes |
| HalfCheetah-v5 | yes | Humanoid-v5 | yes |
| | | HumanoidStandup-v5 | yes |

## Development

```bash
uv sync
uv run pre-commit run --all-files
uv run pytest
```

## Licence

MIT (`LICENSE`). The model files in `src/gymnasium_mjx/assets/` are
Gymnasium's, MIT, copyright OpenAI and the Farama Foundation
(`LICENSES/Gymnasium.txt`).
