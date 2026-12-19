# Where gymnasium-mjx differs from Gymnasium

Gymnasium is the reference: its model files, and its task code translated
line by line. These are the places where results still differ, and why.

## MuJoCo versions

Python 3.12 or newer, MuJoCo 3.8 to 3.15. The range is deliberate: the aim
is Gymnasium's tasks as its results were produced, so the package takes the
MuJoCo versions on which MJX and C MuJoCo agree. MuJoCo 3.16 rewrote C's
capsule-capsule contact, which gymnasium-mjx matches up to 3.15; newer
versions come in once they are checked. MuJoCo 3.7 left with 0.4.0: its
C MuJoCo gives one contact for a capsule on a cylinder, where 3.8 and later
give up to five, which the package follows. From 3.11, C's solver stops earlier
(see below).

## Random draws

The random draws follow Gymnasium's distributions, not its generator's
stream: a reset is a sample of the same initial-state distribution, not the
same sample for the same seed.

## Where MJX and C MuJoCo differ

Gymnasium runs on MuJoCo's C library; MJX departs from it in three places
these tasks meet.

- **Contacts of capsules.** For a capsule on a plane, MJX orients the
  friction pyramid along a fixed axis once the capsule stands more than 60
  degrees from the plane, where C MuJoCo follows the capsule; for a sphere
  or a capsule on a capsule, it moves the contact normal by up to 7e-3. With
  these, one Ant step differed by up to 0.9 in velocity and one Humanoid
  step by 2e-4. The package replaces those three colliders with C MuJoCo's
  rules while its tasks trace MJX (`gymnasium_mjx/contact.py`), so the
  contacts match C's to 1e-14; other users of MJX in the same process are
  untouched. One case is left: two capsules within a few millionths of a
  radian of parallel get two contacts in C and one here.
- **A capsule on a cylinder** (Pusher's gripper on its object). MJX
  searches two contacts on signed distance functions; C MuJoCo uses its
  convex collider: the exact penetration, then up to four more contacts
  found by tilting both geoms by 1e-3 rad. Their normals differed by up to
  0.4, and one Pusher step moved the 8 mg object by up to 1.6 mm, about
  half of what it moved. The package computes C's contacts for this pair
  too (for a positive margin, as Pusher's): they match C's to its own
  convergence (depth 1e-10, point 2e-7, normal 1e-5 at C's tightest), and a
  pushing step matches Gymnasium's to 1.2e-9. C's default tolerance (1e-6)
  leaves its own contacts approximate: Gymnasium's Pusher at that default
  and at 1e-15 differ by up to 5.6e-4 in a step, and on 12% of touching
  random poses C at the two tolerances finds a different number of
  contacts. The capsule fixes are
  proposed to MJX itself
  ([google-deepmind/mujoco#3863](https://github.com/google-deepmind/mujoco/pull/3863);
  the plane-capsule part also in
  [#3678](https://github.com/google-deepmind/mujoco/pull/3678)); once MJX
  has them, the package drops its replacements.
- **Where C's solver stops (MuJoCo 3.11 and later).** C MuJoCo's Newton
  solver stops once its Newton decrement or duality gap is below
  `opt.tolerance` (1e-8; commits 1e66efd11 and c69ef0308), within its
  tolerance of the solution; MJX solves on. Gymnasium's own steps then sit up
  to 4e-8 from MJX's (measured on Reacher and HumanoidStandup), and agree to
  1e-8 once C solves to convergence (tolerance 0), which the float64 checks
  do.
- **No PGS solver.** Humanoid and HumanoidStandup's models ask for PGS,
  which MJX lacks, so they run with Newton's. Both solve the same problem;
  PGS stops at its 50 iterations before converging, and after one step the
  two differ by up to 3e-4 in velocity.
- **Ant learns lower on JAX physics, cause unknown.** SAC trained from
  scratch for 1M steps ends 11% below Gymnasium on Ant with JAX physics
  (90% interval −19% to −3%, 25 seeds against 30), while on MuJoCo Warp it
  ends within noise of Gymnasium (−1.4%, −9% to +6%). One step from
  Gymnasium's states matches in float64, so the gap comes from something a
  single float64 step does not show. Until it is found, use MuJoCo Warp for Ant results meant to
  compare with Gymnasium's ([checks](checks.md#learning-curves)).

## On MuJoCo Warp

`make(task_id, physics="warp")` runs a task on MuJoCo Warp, MJX's GPU
physics, which needs a recent NVIDIA GPU and `warp-lang`.

- **Ant, Humanoid and HumanoidStandup need MuJoCo 3.14 or newer.** Their
  rewards read the bodies' contact forces (`cfrc_ext`); MJX computes them
  on its JAX physics only, and MuJoCo Warp from 3.14, inside a physics
  step. The tasks ask for them in an environment step's last physics step
  only, where Gymnasium reads them. Below 3.14, `make` raises and says to
  upgrade.
- **Capsules on the floor, a deliberate workaround.** MuJoCo Warp's
  capsule-on-plane contact turns its tangent to a fixed axis once a capsule
  stands steeper than 60°, where C MuJoCo keeps it along the capsule; Ant's
  legs stand that steep, and its steps moved by up to 1.4 in velocity.
  gymnasium-mjx gives MuJoCo Warp C MuJoCo's tangent (`warp_contact.py`) on
  the MuJoCo versions it was checked on, 3.14 and 3.15. On another version,
  or if MuJoCo Warp already stepped a capsule on a plane in the process, it
  warns and leaves Warp as it is, and Ant then refuses Warp. Reported as
  [mujoco_warp#1949](https://github.com/google-deepmind/mujoco_warp/issues/1949)
  and fixed by
  [mujoco_warp#1950](https://github.com/google-deepmind/mujoco_warp/pull/1950);
  the workaround goes once a MuJoCo release bundles that fix.
- **A capsule on a cylinder, a deliberate workaround.** MuJoCo Warp finds
  C MuJoCo's first contact between Pusher's gripper and its object but
  none of the up to four more that C adds with a positive margin (Warp's
  `put_model` warns that these pairs get at most one), and one Pusher step
  moved the object by up to 1e-3, about half of what it moved.
  gymnasium-mjx routes the pair to a collider that follows C
  (`warp_capsule_cylinder.py`), on MuJoCo 3.13 to 3.15, where it was
  checked (before 3.13 it does not compile in Warp); it
  matches C's contacts to float32 (point 4e-6, normal 5e-6), and a pushing
  step stays within 2e-4 of Gymnasium's (NVIDIA L40S). On 2,003 touching
  random poses its contact count differs from C's on 0.1% (29% unpatched).
  On another version it warns and leaves Warp as it is. MuJoCo 4 changed
  C's rule for this pair (one or two contacts, found by clipping faces), and
  MuJoCo Warp's main branch matches it on every one of those poses; the
  package targets MuJoCo 3, so the workaround stays until it moves to 4.
- **Room for contacts.** Warp keeps one contact buffer for every
  environment stepped at once. It holds 196,608 contacts, 48 for each of
  4,096 environments; HumanoidStandup, lying on the floor, uses about 20 an
  environment, and Hopper about 2. A step that needs more, or that runs out
  of convex-collision scratch (room for each geom pair in 1,024
  environments), raises an error rather than dropping collisions.
- **Room for constraint rows.** Each environment gets a row for every
  constraint it can reach: each geom pair's most contacts on Warp's own
  collider (two for a capsule on a capsule or on the floor), times the rows
  a contact takes, plus its joint limits. That is 108 rows for Ant and 294
  for Humanoid and HumanoidStandup; the other tasks keep Warp's default of
  64 (`task.warp_constraint_rows`). MJX's own layout gives a capsule pair
  one contact and would leave Humanoid 242. `make(...,
  warp_constraint_rows=N)` gives more, never fewer. The extra rows cost
  little: at 128 environments on an NVIDIA L40S, Ant's 108 rows took 0.7 MB
  more than 64 at its peak, and neither Ant at 108 nor Humanoid at 294
  stepped measurably slower than at 64 or 256 (three runs each, within the
  ±30% spread of a shared card). Under random actions a world uses far
  fewer rows (Ant 27, Humanoid 46, HumanoidStandup 45 at most over 3,000
  steps); a trained Humanoid policy reached 68.
- The capsule collisions made to match C MuJoCo (above) apply to the JAX
  physics only; Warp uses its own.

## How it differs from Brax's MuJoCo tasks

Brax's tasks (checked in brax 0.14.2 against Gymnasium 1.2.0) are a separate
benchmark, and their results are not comparable with Gymnasium's:

- the model files are rewritten: Euler integration instead of RK4, most
  contacts disabled, Humanoid's tendons removed, Walker2d's right foot
  friction 0.9 instead of 1.9, Pusher's object density 1 instead of 0.01;
- there are no contact forces in observations or costs;
- some tasks differ outright: InvertedDoublePendulum's time step (0.02
  instead of 0.05) and velocity noise (0.01 instead of 0.1),
  HumanoidStandup's height reward, Reacher's observation and goal draw;
- the default physics is Brax's own, not MuJoCo's solver.

gymnasium-mjx keeps Gymnasium's model files byte for byte and MuJoCo's
solver (through MJX), and translates each task's code line by line.
