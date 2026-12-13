"""The contacts a task's MJX step sees are C MuJoCo's.

Contract (gymnasium_mjx.contact): for each pair of geometries Gymnasium's
models put in contact, at the same poses, MJX under the package's colliders
finds C MuJoCo's contacts: the same distance, point and frame. The oracle is
C MuJoCo itself. Capsules within mjMINVAL of parallel are left out: there C
makes two contacts and the package one (README). On MuJoCo Warp, under
gymnasium_mjx.warp_contact's patch, a capsule on a cylinder gets C's contacts
too (float32, on Warp's CPU device, so no GPU is needed).
"""

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
import pytest
from mujoco import mjx

from conftest import x64
from gymnasium_mjx.contact import c_contacts

SIZES = {"plane": "5 5 .1", "sphere": ".07", "capsule": ".05 .1"}
# Same arithmetic, different order: 1e-14 measured on these sizes.
TOLERANCE = 1e-12


def pair_model(first, second):
    body = '<body><freejoint/><geom type="{}" size="{}"/></body>'
    fixed = '<geom type="plane" size="{}"/>'
    first_xml = (fixed if first == "plane" else body).format(
        *([first, SIZES[first]] if first != "plane" else [SIZES[first]])
    )
    second_xml = body.format(second, SIZES[second])
    return mujoco.MjModel.from_xml_string(
        f"<mujoco><worldbody>{first_xml}{second_xml}</worldbody></mujoco>"
    )


def random_poses(model, count):
    """Poses where the two geometries often touch: random orientations,
    centres within a few radii."""
    random = np.random.default_rng(0)
    poses = []
    for _ in range(count):
        qpos = np.zeros(model.nq)
        for start in range(0, model.nq, 7):
            rotation = random.normal(size=4)
            qpos[start : start + 7] = [*random.normal(size=3) * 0.08, *rotation]
            qpos[start + 3 : start + 7] /= np.linalg.norm(rotation)
        if model.nq == 14:
            qpos[:3] = 0
        poses.append(qpos)
    return poses


@pytest.mark.parametrize(
    "first, second",
    [("plane", "capsule"), ("sphere", "capsule"), ("capsule", "capsule")],
)
def test_contacts_are_c_mujocos(first, second):
    model = pair_model(first, second)
    compared = 0
    with x64(True):
        mjx_model = mjx.put_model(model)

        @jax.jit
        def forward(qpos):
            with c_contacts():
                data = mjx.make_data(model).replace(qpos=qpos)
                return mjx.forward(mjx_model, data)._impl.contact

        for qpos in random_poses(model, 200):
            reference = mujoco.MjData(model)
            reference.qpos[:] = qpos
            mujoco.mj_forward(model, reference)
            expected = [c for c in reference.contact[: reference.ncon] if c.dist < 0]
            contact = forward(jnp.asarray(qpos))
            touching = np.nonzero(np.asarray(contact.dist) < 0)[0]

            assert len(touching) == len(expected)
            for index, c in zip(touching, expected, strict=True):
                np.testing.assert_allclose(contact.dist[index], c.dist, atol=TOLERANCE)
                np.testing.assert_allclose(contact.pos[index], c.pos, atol=TOLERANCE)
                np.testing.assert_allclose(
                    contact.frame[index].ravel(), c.frame, atol=TOLERANCE
                )
            compared += len(expected)
    # The poses must produce contacts for the comparison to mean anything.
    assert compared > 50


# Pusher's gripper (capsules) on its object (a cylinder), with Pusher's
# margin. C MuJoCo has no capsule-cylinder collider: its convex collider
# finds the penetration (GJK, then EPA), then, as the margin is positive,
# looks for more contacts by tilting both geoms by 1e-3 rad around the
# first one. Its solver is run to 1e-15 here, so C nears the exact geometry
# the package computes. EPA's depth converges fast, its contact point and
# normal slowly: measured, they still move by up to 7e-8 and 5e-6 between
# C at 1e-12 and 1e-15, while the package's stay put. Hence one tolerance
# each.
CAPSULE_CYLINDER = """
<mujoco><option ccd_tolerance="1e-15" ccd_iterations="1000"/><worldbody>
  <body><freejoint/><geom type="capsule" size=".02 .1" margin=".002"/></body>
  <body><freejoint/><geom type="cylinder" size=".05 .05" margin=".002"/></body>
</worldbody></mujoco>"""
CAPSULE_CYLINDER_TOLERANCES = {"dist": 1e-10, "pos": 2e-7, "frame": 1e-5}


def test_capsule_on_cylinder_contacts_are_c_mujocos():
    model = mujoco.MjModel.from_xml_string(CAPSULE_CYLINDER)
    margin = model.geom_margin.sum()  # C and MJX both add the two margins
    compared, extra = 0, 0
    with x64(True):
        mjx_model = mjx.put_model(model)

        @jax.jit
        def forward(qpos):
            with c_contacts():
                data = mjx.make_data(model).replace(qpos=qpos)
                return mjx.forward(mjx_model, data)._impl.contact

        for qpos in random_poses(model, 300):
            reference = mujoco.MjData(model)
            reference.qpos[:] = qpos
            mujoco.mj_forward(model, reference)
            expected = reference.contact[: reference.ncon]
            contact = forward(jnp.asarray(qpos))
            found = np.nonzero(np.asarray(contact.dist) < margin)[0]

            assert len(found) == len(expected)
            for index, c in zip(found, expected, strict=True):
                for name, ours, theirs in [
                    ("dist", contact.dist[index], c.dist),
                    ("pos", contact.pos[index], c.pos),
                    ("frame", contact.frame[index].ravel(), c.frame),
                ]:
                    np.testing.assert_allclose(
                        ours,
                        theirs,
                        atol=CAPSULE_CYLINDER_TOLERANCES[name],
                        err_msg=name,
                    )
            compared += len(expected)
            extra += max(len(expected) - 1, 0)
    # Enough contacts, including the tilted search's extra ones.
    assert compared > 100
    assert extra > 20


# MuJoCo Warp computes in float32: depths to 1e-6 (2.4e-7 measured), points
# and normals to 2e-5 (4e-6 and 5e-6 measured; C's own normals still move by
# 5e-6 at 1e-15). Without the patch Warp keeps only the first contact, so the
# count alone tells the two apart (31 of 300 poses differ).
WARP_CAPSULE_CYLINDER_TOLERANCES = {"dist": 1e-6, "pos": 2e-5, "frame": 2e-5}


# The Warp fix is promised on the releases it was checked on (owner
# 2026-12-06: skip before 3.13); on others patch_warp_capsule_cylinder warns
# and leaves Warp's own collider.
WARP_FIX_RELEASE = (
    mujoco.mj_version() // 1_000_000,
    mujoco.mj_version() // 1_000 % 1_000,
)
WARP_FIX_CHECKED = WARP_FIX_RELEASE >= (3, 13)


@pytest.mark.skipif(
    not WARP_FIX_CHECKED, reason="the Warp fix is checked from MuJoCo 3.13"
)
def test_capsule_on_cylinder_contacts_on_warp_are_c_mujocos():
    wp = pytest.importorskip("warp")
    from mujoco.mjx.third_party import mujoco_warp as mjw

    from gymnasium_mjx.warp_contact import patch_warp_capsule_cylinder

    assert patch_warp_capsule_cylinder()
    model = mujoco.MjModel.from_xml_string(CAPSULE_CYLINDER)
    compared, extra = 0, 0
    with wp.ScopedDevice("cpu"):
        warp_model = mjw.put_model(model)
        data = mjw.make_data(model, nworld=1, naconmax=16)
        for qpos in random_poses(model, 300):
            reference = mujoco.MjData(model)
            reference.qpos[:] = qpos
            mujoco.mj_forward(model, reference)
            expected = reference.contact[: reference.ncon]
            data.qpos.assign(qpos[None].astype(np.float32))
            mjw.forward(warp_model, data)
            count = int(data.nacon.numpy()[0])
            # Warp writes contacts from parallel threads: C's order is the
            # index each contact has within its pair.
            order = np.argsort(data.contact.geomcollisionid.numpy()[:count])
            found = {
                "dist": data.contact.dist.numpy()[:count][order],
                "pos": data.contact.pos.numpy()[:count][order],
                "frame": data.contact.frame.numpy()[:count][order],
            }

            assert count == len(expected)
            for index, c in enumerate(expected):
                for name, theirs in [
                    ("dist", c.dist),
                    ("pos", c.pos),
                    ("frame", c.frame),
                ]:
                    np.testing.assert_allclose(
                        found[name][index].ravel(),
                        np.ravel(theirs),
                        atol=WARP_CAPSULE_CYLINDER_TOLERANCES[name],
                        err_msg=name,
                    )
            compared += len(expected)
            extra += max(len(expected) - 1, 0)
    assert compared > 100
    assert extra > 20


@pytest.mark.skipif(WARP_FIX_CHECKED, reason="covers MuJoCo releases before 3.13")
def test_warp_capsule_cylinder_fix_stays_off_with_a_warning_before_3_13():
    pytest.importorskip("warp")
    from gymnasium_mjx.warp_contact import patch_warp_capsule_cylinder

    with pytest.warns(
        UserWarning, match="capsule-on-cylinder fix for MuJoCo Warp is off"
    ):
        assert patch_warp_capsule_cylinder() is False
