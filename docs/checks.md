# How it is checked

Gymnasium itself, on MuJoCo's C library, is the reference.

- **One step** (`tests/`). From 100 states Gymnasium reaches under random
  actions, one step gives Gymnasium's observation, reward and termination:
  the largest gap measured is 1.5e-10 in float64 (tolerance 1e-8), and
  1.4e-4 in float32 (tolerance 1e-3; the contact solver stops earlier;
  Humanoid's forces of thousands differ by up to 9e-4 of their size).
  Humanoid and HumanoidStandup are compared with Gymnasium switched to
  Newton's solver, as they run here. On MuJoCo Warp (float32 only), the
  same check and the reset check below pass on all eleven tasks (NVIDIA
  L40S, MuJoCo 3.15, warp-lang 1.17).
- **Contacts** (`tests/`). On random poses, each pair of geometries the
  tasks put in contact gives C MuJoCo's contacts to 1e-12; Pusher's
  capsule on a cylinder, which C finds with an iterative solver, to that
  solver's convergence (depth 1e-10, point 2e-7, normal 1e-5).
- **Pushing** (`tests/`). The states above come from random actions, which
  almost never bring Pusher's gripper to its object. From 10 states where
  it touches the object, one step gives Gymnasium's observation and reward
  within 1e-8 (largest gap 1.2e-9), against Gymnasium with its solvers run
  to convergence.
- **Whole episodes without contacts** (`tests/`). The four contact-free
  tasks follow Gymnasium's trajectory for 40 steps within 1e-9 in float64.
  With contacts, gaps of 1e-15 grow along a trajectory, as between any two
  MuJoCo builds, so `tools/drift.py` reports how far and how fast instead.
- **Resets** (`tests/`): the first observation from Gymnasium's reset state,
  and the initial-state distributions' bounds and moments.
- **The same policy** (`tools/same_policy.py`). A trained SAC actor runs on
  both sides for 100 episodes each. The mean returns are equivalent within
  ±2% (two one-sided tests at 5%) on eight tasks: HalfCheetah, Swimmer,
  Walker2d and Hopper (RL Zoo actors, on JAX physics and MuJoCo Warp), and
  Humanoid, HumanoidStandup, InvertedDoublePendulum and Pusher (SB3 actors
  trained on Gymnasium, on MuJoCo Warp). On Ant, InvertedPendulum and
  Reacher every interval contains zero, but 100 episodes are too few to
  show ±2%.
- **Learning curves** (below): the same agent learns the same on both sides,
  on every task with MuJoCo Warp and on all but Ant with JAX physics.

## Learning curves

SAC ([Ajax](https://github.com/YannBerthelot/Ajax)'s, same settings and
seeds) trained for 1M steps on Gymnasium and on gymnasium-mjx. Mean
evaluation return with a 95% band:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/YannBerthelot/gymnasium-mjx/main/docs/curves-dark.png">
  <img alt="SAC learning curves on Gymnasium, JAX physics and MuJoCo Warp, all eleven tasks: the three overlap, except Ant on JAX physics, which ends lower" src="https://raw.githubusercontent.com/YannBerthelot/gymnasium-mjx/main/docs/curves-light.png">
</picture>

Final return, the mean of each seed's last 10 evaluations (the last 100k
steps), against Gymnasium's (90% interval, Welch):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/YannBerthelot/gymnasium-mjx/main/docs/final-return-dark.png">
  <img alt="Final SAC return on gymnasium-mjx minus Gymnasium's, per task: every interval contains zero except Ant on JAX physics, 11% lower" src="https://raw.githubusercontent.com/YannBerthelot/gymnasium-mjx/main/docs/final-return-light.png">
</picture>

| Task | Seeds (Gymnasium / JAX / Warp) | Gymnasium | JAX physics | MuJoCo Warp |
|---|---|---:|---|---|
| InvertedPendulum-v5 | 10 / 10 / 10 | 982 | +1.1% (−1.4 to +3.6) | +0.9% (−1.7 to +3.6) |
| InvertedDoublePendulum-v5 | 10 / 10 / 10 | 9,358 | −0.0% (−0.0 to +0.0) | −1.0% (−2.6 to +0.6) |
| Reacher-v5 | 10 / 10 / 10 | −3.4 | +1.1% (−1.6 to +3.8) | +1.7% (−0.8 to +4.3) |
| Swimmer-v5 | 86 / 80 / 90 | 73 | −1.4% (−8.4 to +5.6) | +4.6% (−2.5 to +11.6) |
| HalfCheetah-v5 | 20 / 20 / 10 | 10,438 | +1.8% (−2.1 to +5.7) | +1.0% (−4.8 to +6.9) |
| Hopper-v5 | 20 / 20 / 10 | 2,897 | +2.4% (−7.5 to +12.4) | +7.3% (−2.7 to +17.3) |
| Walker2d-v5 | 10 / 20 / 10 | 4,296 | +3.6% (−3.3 to +10.6) | +5.0% (−3.2 to +13.1) |
| Pusher-v5 | 10 / 10 / 10 | −23.5 | +1.3% (−1.1 to +3.6) | +0.1% (−1.8 to +2.0) |
| Ant-v5 | 30 / 25 / 30 | 4,388 | **−11.1% (−19.2 to −2.9)** | −1.4% (−8.7 to +6.0) |
| Humanoid-v5 | 10 / 10 / 10 | 5,092 | −1.3% (−5.4 to +2.7) | −0.6% (−4.9 to +3.8) |
| HumanoidStandup-v5 | 10 / 10 / 10 | 145,390 | +4.2% (−3.5 to +11.9) | +2.4% (−5.4 to +10.3) |

Every interval contains zero but one: Ant on JAX physics ends 11% below
Gymnasium, on 25 seeds against 30. Its cause is not known yet (see
[differences.md](differences.md)); on MuJoCo Warp, Ant learns as on
Gymnasium. Pusher's runs use the package's contacts for a capsule on a
cylinder (0.4.0).

The runs on HalfCheetah, Hopper and Walker2d for Gymnasium and JAX physics
come from an earlier Ajax (2026-11-09); every other run is Ajax 21570bc2
(2026-11-29), with the same package versions on each machine (bob, flanders
and smithers). The training script is Ajax's `benchmarks/mujoco_curves.py`
(it needs an agent).

The same trained policy on each side, mean return over 100 episodes:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/YannBerthelot/gymnasium-mjx/main/docs/same-policy-dark.png">
  <img alt="The same trained SAC policy's mean return on gymnasium-mjx minus Gymnasium's, per task: within 2% where measured precisely enough" src="https://raw.githubusercontent.com/YannBerthelot/gymnasium-mjx/main/docs/same-policy-light.png">
</picture>

## Speed

Environment steps per second under uniform random actions, resetting ended
episodes, compilation excluded (`tools/speed.py`). Gymnasium runs its vector
environments on CPU, in one process ("sync") or one per environment
("async"); gymnasium-mjx runs a jitted scan of a vmapped step, on MJX's JAX
physics ("mjx") or on MuJoCo Warp ("warp"). The README's figure keeps
Gymnasium's faster mode at each size; `tools/plot_speed.py` draws it and the
table from the rows.

Each rate is one timed run of 300 steps per environment after a warm-up
run. The Gymnasium side ran on a host shared with other jobs (load about 75
of 192 cores), so its async rates are a floor; even at several times these,
MuJoCo Warp stays ahead from a thousand environments.

MJX and MuJoCo Warp pay off with many environments on a GPU. With one or a few
environments on a CPU, C MuJoCo is faster. Each task compiles once per batch
size, which takes from seconds to minutes.

## Tools

```bash
uv run python tools/drift.py --episodes 10 --dtype float32
uv run python tools/same_policy.py --weights sac-Hopper-v3.npz --task Hopper-v5
uv run python tools/speed.py --task Hopper-v5 --envs 1 256 4096 --side warp mjx sync async
uv run --with matplotlib python tools/plot_speed.py speed.jsonl docs/
```

Both need Gymnasium (`pip install "gymnasium[mujoco]"`). `same_policy.py`
reads an RL Zoo SAC actor (`sb3/sac-<task>-v3` on Hugging Face) saved as
plain arrays under its PyTorch parameter names.
