# Changelog

## Unreleased

Upgrade notes: Pusher's results change. Its gripper (capsules) touched the
object (a cylinder) through MJX's contacts, which were not C MuJoCo's: one
step moved the object by up to 1.6 mm more or less than Gymnasium did, and
SAC learned Pusher 5% worse on MJX and 9% worse on MuJoCo Warp than on
Gymnasium. Re-run Pusher results made with an earlier version.

- Pusher on MJX: C MuJoCo's contacts for a capsule on a cylinder, in place
  of MJX's (`gymnasium_mjx/contact.py`), as for the capsule pairs before.
  One step from a state where the gripper touches the object now gives
  Gymnasium's values within 1.2e-9 (Gymnasium's convex solver run to
  convergence); it differed by up to 1.6e-3.
- Pusher on MuJoCo Warp: the same contacts, from a Warp collider
  (`gymnasium_mjx/warp_capsule_cylinder.py`) that the pair is routed to on
  MuJoCo 3.15. Warp kept only the first of C's contacts, and one step
  differed by up to 1e-3.
- MuJoCo 4.0.1 is supported beside 3.7 to 3.15 (`mujoco` and `mujoco-mjx`
  `>=3.7,!=3.16.*,!=3.17.*,!=4.0.0,<4.1`; the lock stays on 3.15). C
  MuJoCo 4 changed its contacts for a capsule on a cylinder: one, or two
  when the capsule lies within about 5 degrees of a cap's plane (its line
  clipped to the cap), where C 3 found up to five by tilting both geoms.
  `contact.py` follows the installed version's rule: on 4.0.1 it matches C
  on 300 random and 100 capsule-on-cap poses (depth and point 2e-7, normal
  1e-5, at C's tightest solver). MuJoCo Warp 4.0.1 already clips as C 4
  does, so `patch_warp_capsule_cylinder` leaves it as it is there.

  Upgrade notes for MuJoCo 4: Pusher's results differ between MuJoCo 3 and
  4, because C MuJoCo itself changed the gripper's contacts with the
  object. From the same 30 touching states, one Gymnasium step on C 4.0.1
  moves the object by up to 1.2 mm differently than on C 3.15 (0.13 mm in
  the median), and the gripper keeps 1 or 2 contacts where it had 1 to 6.
  Compare Pusher results only within one MuJoCo major version.
- Tests: Ant's float32 one-step check allows its contact forces 1e-5 of the
  step's largest constraint force on top of 1e-3 (owner-approved). On
  MuJoCo 4.0.1 one step reaches joint limits at 784 N beside a 5.3 N foot
  contact, and float32 rounding leaves 2.5e-3 on an observed torque;
  float64 matches C there to 1e-14.
- `set_state` sizes MJX's contacts under the package's colliders, so a
  collider giving more contacts than MJX's keeps them all.
- README: speed figure and table (Gymnasium on CPU against MJX and MuJoCo
  Warp on a GPU), and a summary of the checks against Gymnasium.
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
