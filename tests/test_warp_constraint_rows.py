"""MuJoCo Warp's constraint rows per world (njmax).

Contract (agreed with the EVarEst session, 2026-12-13): on MuJoCo Warp each
world has room for every constraint row it can reach, so a step never drops
one: each collision pair's most contacts on Warp's own collider, times the rows
a contact takes (pyramidal cone: 1 for condim 1, 2 (condim - 1) otherwise),
plus a row for each limited joint, each DOF with friction loss and each
equality row, and never less than MuJoCo Warp's own default of 64. A user can
ask for more with make(..., warp_constraint_rows=N); fewer than the task's
count is refused, naming the count.

Found by a crash: a Humanoid SAC run of 30 worlds stopped with "a world needed
68 constraint rows and has room for 64", the default the package left.

Expected counts, by hand from the models' collision pairs (MJX's contact
layout groups them) and Warp's colliders (collision_primitive_core: a
capsule-capsule or plane-capsule pair returns up to 2 contacts, the others
these tasks use 1):
- Ant: 12 capsule-floor pairs x 2 x 4 rows + 1 sphere-floor x 1 x 4 = 100,
  plus 8 limited joints = 108.
- Humanoid and HumanoidStandup: self-contacts are condim 1 (1 row): 52
  capsule-capsule x 2 + 47 capsule-sphere + 10 sphere-sphere = 161; with the
  floor (condim 3, 4 rows): 12 capsule-floor x 2 x 4 + 5 sphere-floor x 4 =
  116; plus 17 limited joints: 294. MJX's own layout gives a capsule pair one
  slot, so its count (242) is short wherever two capsules lie parallel.
- Hopper (41) and Walker2d (62) stay at Warp's 64.
"""

import jax
import mujoco
import numpy as np
import pytest

from gymnasium_mjx import make
from test_tasks import WARP

warp = pytest.importorskip("warp")

pytestmark = pytest.mark.skipif(
    mujoco.mj_version() < 3_014_000,
    reason="Ant and the Humanoids run on MuJoCo Warp from MuJoCo 3.14",
)


@pytest.mark.parametrize(
    ("task_id", "rows"),
    [
        ("Ant-v5", 108),
        ("Humanoid-v5", 294),
        ("HumanoidStandup-v5", 294),
        ("Hopper-v5", 64),
        ("Walker2d-v5", 64),
    ],
)
def test_a_warp_world_has_room_for_every_row_it_can_reach(task_id, rows):
    task = make(task_id, physics="warp")

    data = task.reset(jax.random.key(0)).data

    assert task.warp_constraint_rows == rows
    assert int(data._impl.njmax) == rows  # what MuJoCo Warp itself allocates


@pytest.mark.parametrize("task_id", ["Ant-v5", "Humanoid-v5"])
def test_the_room_covers_mjx_s_own_constraint_layout(task_id):
    """A property: Warp's room holds every row MJX's JAX physics lays out for
    the same model (each pair's contact slots, limits, friction losses and
    equalities), as Warp's colliders give each pair at least MJX's slots."""
    from mujoco.mjx._src import constraint

    data = make(task_id).reset(jax.random.key(0)).data
    layout = int(np.asarray(data._impl.efc_type).shape[0])
    assert sum(constraint.counts(np.asarray(data._impl.efc_type))) == layout

    assert make(task_id, physics="warp").warp_constraint_rows >= layout


def test_a_user_can_ask_for_more_rows():
    task = make("Humanoid-v5", physics="warp", warp_constraint_rows=400)

    data = task.reset(jax.random.key(0)).data

    assert task.warp_constraint_rows == 400
    assert int(data._impl.njmax) == 400


def test_fewer_rows_than_the_task_needs_are_refused():
    with pytest.raises(ValueError, match="294"):
        make("Humanoid-v5", physics="warp", warp_constraint_rows=256)


def test_the_rows_keyword_is_refused_on_the_jax_physics():
    with pytest.raises(ValueError, match="warp"):
        make("Humanoid-v5", warp_constraint_rows=400)


PARALLEL_CAPSULES = """
<mujoco><worldbody>
  <body><freejoint/><geom type="capsule" fromto="0 0 0 0.4 0 0" size=".05"/></body>
  <body><freejoint/><geom type="capsule" fromto="0 0 .099 0.4 0 .099" size=".05"/></body>
</worldbody></mujoco>"""


def test_two_parallel_capsules_get_two_contacts_on_warp():
    """Why the room counts 2 per capsule pair, not MJX's 1 slot: on Warp, two
    capsules lying parallel and touching along their length get two contacts
    (collision_primitive_core.capsule_capsule's parallel branch)."""
    from mujoco.mjx.third_party import mujoco_warp as mjw

    model = mujoco.MjModel.from_xml_string(PARALLEL_CAPSULES)
    with warp.ScopedDevice("cpu"):
        warp_model = mjw.put_model(model)
        data = mjw.make_data(model, nworld=1, naconmax=16)
        mjw.forward(warp_model, data)
        contacts = int(data.nacon.numpy()[0])

    assert contacts == 2


def random_rollout(task, worlds: int, steps: int) -> int:
    """Steps worlds under uniform random actions (the robots fall and lie on
    the floor, where they touch it most) and returns the most constraint rows
    any world used in any step. An overflow stops the run with an error."""
    states = jax.jit(jax.vmap(task.reset))(jax.random.split(jax.random.key(0), worlds))
    low, high = task.action_bounds
    step = jax.vmap(task.step)

    @jax.jit
    def run(states, key):
        def body(carry, key):
            states, most = carry
            action = jax.random.uniform(
                key, (worlds, task.action_size), minval=low, maxval=high
            )
            states = step(states, action)
            return (states, jax.numpy.maximum(most, states.data._impl.nefc.max())), None

        keys = jax.random.split(key, steps)
        return jax.lax.scan(body, (states, jax.numpy.zeros((), int)), keys)[0]

    states, most = jax.block_until_ready(run(states, jax.random.key(1)))
    return int(most)


@WARP
@pytest.mark.parametrize("task_id", ["Ant-v5", "Humanoid-v5", "HumanoidStandup-v5"])
def test_wide_random_rollouts_never_run_out_of_rows(task_id):
    """In practice, within the bound: 128 worlds, 3,000 random steps."""
    task = make(task_id, physics="warp")

    most = random_rollout(task, worlds=128, steps=3000)

    print(f"{task_id}: most rows a world used {most} of {task.warp_constraint_rows}")
    assert most <= task.warp_constraint_rows


@WARP
def test_a_world_with_fewer_rows_than_it_uses_stops_the_run():
    """The planted fault: Humanoid given 40 rows, below the 47 its random
    rollout reaches (bob L40S, 2026-12-14), stops on the overflow check
    instead of dropping rows. Random actions reach 47 (Humanoid) and 52
    (HumanoidStandup) rows, so they cannot show the 64 the package left
    before: a trained SAC policy reached 68 (the EVarEst crash)."""
    task = make("Humanoid-v5", physics="warp")
    task.warp_constraint_rows = 40

    with pytest.raises(Exception, match="constraint rows"):
        random_rollout(task, worlds=128, steps=3000)
