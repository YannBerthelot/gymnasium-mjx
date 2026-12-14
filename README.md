<div align="center">

# gymnasium-mjx

**Gymnasium's MuJoCo tasks on the GPU.**<br>
Same tasks, same learning, 50 seeds in little more than the time of one.

[![PyPI](https://img.shields.io/pypi/v/gymnasium-mjx)](https://pypi.org/project/gymnasium-mjx/)
[![Python](https://img.shields.io/pypi/pyversions/gymnasium-mjx)](https://pypi.org/project/gymnasium-mjx/)
[![CI](https://github.com/YannBerthelot/gymnasium-mjx/actions/workflows/ci.yml/badge.svg)](https://github.com/YannBerthelot/gymnasium-mjx/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

</div>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/YannBerthelot/gymnasium-mjx/main/docs/hero-dark.png">
  <img alt="Left: SAC returns on gymnasium-mjx against Gymnasium lie on the diagonal. Middle: 50 seeds of SAC on Hopper take 1.5 hours on gymnasium-mjx against 10 on Gymnasium. Right: steps per second grow with the number of environments on gymnasium-mjx and fall on Gymnasium." src="https://raw.githubusercontent.com/YannBerthelot/gymnasium-mjx/main/docs/hero-light.png">
</picture>

All eleven of Gymnasium's v5 MuJoCo tasks, stepped in JAX on
[MJX](https://mujoco.readthedocs.io/en/stable/mjx.html) or
[MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp). Your JAX
agent and thousands of environments compile into one program on the GPU.

|  |  |
|---|---|
| 🎯 **The same tasks** | Gymnasium's model files, byte for byte, and its task code, line by line. Returns compare with published Gymnasium results. |
| ✅ **The same results** | One step from Gymnasium's own states matches to 1e-8, and SAC trained from scratch ends within noise of Gymnasium on all eleven tasks with MuJoCo Warp (below). |
| ⚡ **Many seeds at once** | 50 seeds of SAC on Hopper in **1.5 hours** on one GPU, against 10 on Gymnasium and 84 with Stable-Baselines3. |
| 🔁 **One line to switch** | `gymnasium.make("Hopper-v5")` becomes `gymnasium_mjx.make("Hopper-v5")`. |

## Quickstart

```bash
pip install gymnasium-mjx                 # jax, mujoco and mujoco-mjx only
pip install "gymnasium-mjx[playground]"   # and the mujoco_playground adapter
pip install "gymnasium-mjx[warp]"         # and MuJoCo Warp, on an NVIDIA GPU
```

Python 3.12 or newer, MuJoCo 3.8 to 3.15 (3.14 or newer for Ant and the
Humanoids on MuJoCo Warp).

```python
import jax
import gymnasium_mjx

task = gymnasium_mjx.make("Hopper-v5")  # physics="warp" for MuJoCo Warp
states = jax.vmap(task.reset)(jax.random.split(jax.random.key(0), 4096))
actions = jax.numpy.zeros((4096, task.action_size))
states = jax.jit(jax.vmap(task.step))(states, actions)  # 4,096 Hoppers, one step
```

## Coming from Gymnasium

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
environments at once are a `vmap`, and the whole step can be jitted, as in
the quickstart.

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

## Speed

The speed-up is real where it matters in research: **many seeds**. An
agent written in JAX, such as [Ajax](https://github.com/YannBerthelot/Ajax),
trains all its seeds as one program on the GPU, environments included.

### 50 seeds, 1M steps each

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/YannBerthelot/gymnasium-mjx/main/docs/training-time-dark.png">
  <img alt="Hours to train 50 seeds for SAC and PPO on Hopper and HalfCheetah: under 1.5 hours on MuJoCo Warp, 7 to 84 hours on Gymnasium" src="https://raw.githubusercontent.com/YannBerthelot/gymnasium-mjx/main/docs/training-time-light.png">
</picture>

| Hours to train 50 seeds | SB3 + Gymnasium | Ajax + Gymnasium | Ajax + gymnasium-mjx (MJX) | Ajax + gymnasium-mjx (Warp) |
|---|---:|---:|---:|---:|
| SAC, Hopper | 84 | 10.1 | 11.6 | **1.5** |
| SAC, HalfCheetah | 83 | 9.0 | 5.3 | **0.9** |
| PPO, Hopper | 13.2 | 8.7 | 9.1 | **1.2** |
| PPO, HalfCheetah | 17.5 | 7.3 | 5.7 | **0.5** |

- **7 to 14 times faster** than the same agent on Gymnasium, and **11 to
  95 times faster** than Stable-Baselines3.
- **Seeds are almost free:** SAC on Hopper takes 0.9 hours for 1 seed, 1.1
  for 10 and 1.5 for 50.
- On Gymnasium, seeds train one after another (one seed timed, times 50);
  on gymnasium-mjx, Ajax trains the 50 together (measured).
- All on one machine: each seed on Gymnasium gets one CPU core, Ajax gets
  one NVIDIA L40S (details below).

The gain comes from stepping many environments in one program. An agent
that steps one environment at a time from Python gains nothing: SB3 on
gymnasium-mjx, through its Gymnasium interface, is 1.2 to 10 times slower
than on Gymnasium itself.

### Steps per second

Random actions, ended episodes reset, compilation excluded. Gymnasium runs
C MuJoCo on the CPU in its best vector mode for each size; gymnasium-mjx
runs a jitted, vmapped step on the GPU.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/YannBerthelot/gymnasium-mjx/main/docs/speed-dark.png">
  <img alt="Steps per second against the number of environments: MuJoCo Warp and MJX on a GPU overtake Gymnasium on a CPU from a few hundred environments" src="https://raw.githubusercontent.com/YannBerthelot/gymnasium-mjx/main/docs/speed-light.png">
</picture>

<details>
<summary>Best rate of each side, per task</summary>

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

</details>

With one or a few environments C MuJoCo is faster. MuJoCo Warp overtakes it
between 16 and 256 environments depending on the task, MJX around 256 on
the light tasks. MuJoCo Warp also compiles faster: 1 to 26 seconds per
batch size, against 5 to 78 for MJX.

### MJX or MuJoCo Warp?

|  | MuJoCo Warp | MJX |
|---|---|---|
| Speed | fastest on every task; 1 to 50 seeds costs 1.6x | 3.3x from 1 seed to 50; on the Humanoids, no faster than C MuJoCo below 4,096 environments |
| Devices | NVIDIA GPUs | any JAX device |
| Precision | float32 | float32 or float64 |
| Learning, against Gymnasium | within noise on all eleven tasks | within noise on ten; Ant ends 11% lower ([why it's open](docs/differences.md)) |
| Gradients | not checked | forward mode (`jax.jvp`, `jax.jacfwd`) matches finite differences; reverse mode only with `opt.iterations = 1` |

<details>
<summary><b>Hardware and method</b>: one machine, 2x AMD EPYC 9454 and an NVIDIA L40S</summary>

Every number above comes from **one machine**, each side on its own share:

- **CPU:** 2x AMD EPYC 9454 (96 cores, 192 threads), shared with other jobs.
- **GPU:** NVIDIA L40S, 46 GB.
- **SB3:** one dedicated CPU core per seed; its networks on the L40S for
  SAC and on the CPU for PPO, whichever was faster.
- **Ajax:** one dedicated L40S and about one CPU core. On Gymnasium, its
  agent runs on the GPU and steps C MuJoCo on the CPU.
- **Software:** MuJoCo 3.15, warp-lang 1.17, JAX 0.12.

The comparison is one GPU against one CPU core per seed. With spare cores,
Gymnasium's seeds can run side by side, and its 50-seed times shrink by up
to the number of cores given to them.

Timings: `tools/speed.py` for steps per second (one run of 300 steps per
environment for each point; Gymnasium in one process at every size, and in
one process per environment at 16 and 64), and full 1M-step training runs
for the training table (one run per cell).

</details>

## Same results as Gymnasium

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
| The same trained SAC policy, 100 episodes a side | mean return equivalent within ±2% on eight tasks; on Ant, InvertedPendulum and Reacher no difference found, but 100 episodes are too few to show ±2% |
| SAC (Ajax's) trained from scratch, 1M steps, same settings, 10 to 90 seeds | the same final return within noise on all eleven tasks with MuJoCo Warp, and on ten with JAX physics (Ant: 11% lower) |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/YannBerthelot/gymnasium-mjx/main/docs/final-return-dark.png">
  <img alt="Final SAC return on gymnasium-mjx minus Gymnasium's, per task, with 90% intervals: every interval contains zero except Ant on JAX physics, 11% lower" src="https://raw.githubusercontent.com/YannBerthelot/gymnasium-mjx/main/docs/final-return-light.png">
</picture>

Learning curves, the per-task table and how to rerun each check:
[docs/checks.md](docs/checks.md). Where MJX and MuJoCo Warp still depart
from C MuJoCo, and what the package does about it:
[docs/differences.md](docs/differences.md).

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

---

This is not a Farama Foundation project. The model files are Gymnasium's,
under its MIT licence (`LICENSES/Gymnasium.txt`).
