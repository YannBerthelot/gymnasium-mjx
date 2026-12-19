# Changelog

## Unreleased

- On MuJoCo Warp, Ant, Humanoid and HumanoidStandup compute the bodies'
  contact forces (`cfrc_ext`) in the last of an environment step's five
  physics substeps, where Gymnasium reads them, and no longer in all five.
  About 8% less time per step on Humanoid and 5% on Ant (L40S). Results do
  not change: every field of the state is bit-for-bit the same on a CPU; on
  a GPU, where MuJoCo Warp does not repeat itself exactly, the old and new
  steps differ as two runs of the old one do.

## 0.4.0

Upgrade notes: Pusher's results change. Its gripper (capsules) touched the
object (a cylinder) through MJX's contacts, which were not C MuJoCo's: one
step moved the object by up to 1.6 mm more or less than Gymnasium did, and
SAC learned Pusher 5% worse on MJX and 9% worse on MuJoCo Warp than on
Gymnasium. Re-run Pusher results made with an earlier version. MuJoCo 3.8 is
now the oldest supported version: upgrade `mujoco` and `mujoco-mjx` from 3.7.

- MuJoCo Warp gives each environment a constraint row for everything it can
  reach (`task.warp_constraint_rows`): 108 for Ant, 294 for Humanoid and
  HumanoidStandup, Warp's default of 64 for the rest. Every task ran with
  64, and 30 Humanoid environments stopped with "a world needed 68
  constraint rows and has room for 64". `make(...,
  warp_constraint_rows=N)` gives more, never fewer.
- MuJoCo 3.8 to 3.15 (was 3.7 to 3.15). On 3.7, C MuJoCo gives one contact
  for a capsule on a cylinder, where 3.8 to 3.15 give up to five (measured
  on 300 random poses), and the package follows the later rule.
- Pusher on MJX: C MuJoCo's contacts for a capsule on a cylinder, in place
  of MJX's (`gymnasium_mjx/contact.py`), as for the capsule pairs before.
  One step from a state where the gripper touches the object now gives
  Gymnasium's values within 1.2e-9 (Gymnasium's convex solver run to
  convergence); it differed by up to 1.6e-3.
- Pusher on MuJoCo Warp: the same contacts, from a Warp collider
  (`gymnasium_mjx/warp_capsule_cylinder.py`) that the pair is routed to on
  MuJoCo 3.13 to 3.15. Warp kept only the first of C's contacts, and one
  step differed by up to 1e-3. Before 3.13 the collider does not compile in
  Warp, so Pusher keeps Warp's own contacts there, with a warning.
- `set_state` sizes MJX's contacts under the package's colliders, so a
  collider giving more contacts than MJX's keeps them all.
- A task in float64 (JAX's x64) takes a float32 action: `step` casts the
  action to the control's dtype. It failed in the substep scan before.
- README: a summary figure (same learning, 50 seeds' training time, steps
  per second), the time to train 50 seeds with SB3 and Ajax on each
  physics, the speed figure and table (Gymnasium on CPU against MJX and
  MuJoCo Warp on a GPU), the hardware behind them, and a summary of the
  checks against Gymnasium.
- Checks: SAC trained from scratch on all eleven tasks, on JAX physics and
  MuJoCo Warp, 10 to 90 seeds (`docs/checks.md`): within noise of
  Gymnasium everywhere but Ant on JAX physics, which ends 11% lower (90%
  interval −19% to −3%; `docs/differences.md`). The same trained policy on
  seven more tasks on MuJoCo Warp: equivalent within ±2% on four,
  inconclusive on three.
- On MuJoCo Warp, the contact buffer holds 4,096 environments of 48
  contacts (196,608), up from 1,024 (49,152): HumanoidStandup, about 20
  contacts an environment, stopped with an error at 4,096. The
  convex-collision scratch stays sized for 1,024 environments.
- On MuJoCo Warp, a step that runs out of convex-collision (GJK/EPA)
  scratch now stops with an error, as a contact or constraint overflow
  does. MuJoCo Warp skipped those collisions and only set a flag that
  nothing read. 4,096 Pusher environments, the task with convex pairs,
  stay within room over 200 random steps.
- `tools/speed.py --side warp` times MuJoCo Warp; `tools/plot_speed.py`
  draws the speed figure.

## 0.3.0

Upgrade notes: `PlaygroundTask` now maps its actions, so results through it
change on Humanoid, HumanoidStandup, InvertedPendulum and Pusher.

- `PlaygroundTask` maps actions in [-1, 1] onto Gymnasium's action space
  (each motor's ctrlrange), clipping first, as SB3-style agents rescale onto
  Gymnasium's. It passed them through unchanged, and Playground's agents act
  in [-1, 1]: on Humanoid and HumanoidStandup (motors ±0.4) any action past
  0.4 saturated the motor while the control cost charged it in full, and
  InvertedPendulum (±3) and Pusher (±2) reached a third and a half of their
  range. SAC on Humanoid ended 12% below Gymnasium's (4,463 against 5,092,
  10 seeds a side); with the mapping it ends at 5,025, 1.3% below and
  within the noise (p = 0.57).
- `GymnasiumTask.action_bounds`: Gymnasium's action space, (low, high), the
  units `step` takes. The task itself is unchanged.

## 0.2.0

All eleven of Gymnasium's v5 MuJoCo tasks, MuJoCo up to 3.15, and MuJoCo
Warp for every task.

Upgrade notes: the contact change below can move results on the tasks
whose capsules touch the floor or each other (HalfCheetah, Hopper, Walker2d,
Pusher). One step stays within 1e-8 of Gymnasium's, as before, but
trajectories with contacts can drift apart from 0.1.0's, as between two
MuJoCo builds: compare runs across the two versions statistically.

- Ant-v5, Humanoid-v5 and HumanoidStandup-v5, with the contact forces
  (`cfrc_ext`) in their observations and costs. Humanoid's models ask for
  the PGS solver, which MJX lacks; they run with Newton's.
- C MuJoCo's contacts for a capsule on a plane, a sphere on a capsule and two
  capsules, in place of MJX's, while the tasks trace MJX. MJX's differed in
  the friction pyramid's orientation and in the contact normal.
- `set_state` keeps the positions as given, as C MuJoCo does: MJX normalised
  free joints' quaternions, which changed the first observation of a reset.
- MuJoCo 3.11 to 3.15 too (was 3.7 to 3.10). From 3.11, C MuJoCo's Newton
  solver stops once it is within `opt.tolerance` of the solution, so
  Gymnasium's own steps sit up to 4e-8 from MJX's (measured on Reacher and
  HumanoidStandup); MJX solves on.
- Ant, Humanoid and HumanoidStandup run on MuJoCo Warp (`physics="warp"`)
  from MuJoCo 3.14, which computes their contact forces after each step.
  Below 3.14 they refuse Warp and say to upgrade.
- On MuJoCo Warp, C MuJoCo's tangent for a capsule on a plane, a deliberate
  workaround while MuJoCo Warp falls back to a fixed axis on capsules
  steeper than 60° (Ant's legs moved by up to 1.4 in velocity). Applied on
  MuJoCo 3.14 and 3.15 only; elsewhere it warns and Ant refuses Warp.
- On MuJoCo Warp, the convex-collision (GJK/EPA) buffer has a slot for each
  of a task's geom pairs in 1,024 worlds, not for the whole contact buffer:
  each physics call allocates scratch for every slot (320 MB a call on
  Pusher, now 47 MB at most), and each CUDA graph Warp keeps reserves
  addresses for it. On an 11 GB GPU, new graphs failed after a few PPO
  evaluations on Pusher with under 1.4 GB in use. Ported from Ajax.
- A `warp` extra, and the `playground` extra now installs the warp-lang
  that the installed MJX release was built against: MJX imports warp-lang
  when present, and another version fails at import.

## 0.1.0

First release. Gymnasium's v5 MuJoCo tasks on MJX, moved out of Ajax
(`ajax.environments.mujoco`), where they were added:

- InvertedPendulum, InvertedDoublePendulum, Reacher, Swimmer, HalfCheetah,
  Hopper, Walker2d and Pusher, built by `make("<id>")`, listed in `TASKS`.
- `State`, the task's state between steps, and `GymnasiumTask`, the base
  class; the package needs only `jax`, `mujoco` and `mujoco-mjx`, with
  MuJoCo 3.7 to 3.10, the versions on which MJX and C MuJoCo agree.
- `gymnasium_mjx.playground.PlaygroundTask` (the `playground` extra): a task
  as a mujoco_playground environment, for Playground's wrappers.
- `tools/drift.py` and `tools/same_policy.py`, the checks against Gymnasium
  that the README reports, and `tools/plot_curves.py`, which draws its
  learning-curve figure.

Upgrade notes for Ajax users: Ajax's `"mujoco:<id>"` ids are unchanged. The
reset draws match Ajax's for the same key.
