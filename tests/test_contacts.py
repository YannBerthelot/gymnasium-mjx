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
# finds the penetration (GJK, then EPA), then looks for more contacts. C 3
# tilts both geoms by 1e-3 rad around the first contact, as the margin is
# positive (up to five contacts). C 4 clips the capsule's line against a cap
# the capsule lies along, within mjEDGE_TOL (about 5 degrees) of its plane
# (up to two contacts). Its solver is run to 1e-15 here, so C nears the
# exact geometry the package computes. EPA's depth converges fast, its
# contact point and normal slowly: measured, they still move by up to 7e-8
# and 5e-6 between C at 1e-12 and 1e-15, while the package's stay put.
# Hence one tolerance each.
CAPSULE_CYLINDER = """
<mujoco><option ccd_tolerance="1e-15" ccd_iterations="1000"/><worldbody>
  <body><freejoint/><geom type="capsule" size=".02 .1" margin=".002"/></body>
  <body><freejoint/><geom type="cylinder" size=".05 .05" margin=".002"/></body>
</worldbody></mujoco>"""
CAPSULE_CYLINDER_TOLERANCES = {"dist": 1e-10, "pos": 2e-7, "frame": 1e-5}
if mujoco.mj_version() >= 4_000_000:
    # C 4's clipped contacts take their depth from EPA's contact point (the
    # capsule's line passes through it), so it converges as slowly as the
    # point: 4.8e-8 measured on 4,000 poses over a cap.
    CAPSULE_CYLINDER_TOLERANCES["dist"] = CAPSULE_CYLINDER_TOLERANCES["pos"]


def capsule_on_cap_poses(count):
    """The cylinder upright at the origin, the capsule lying over or under
    it, at most 0.1 rad from level: where C 4 clips, on both sides of its
    5 degree bound."""
    random = np.random.default_rng(1)
    poses = []
    for _ in range(count):
        side = random.choice([-1.0, 1.0])
        height = side * (0.07 + random.uniform(-0.03, 0.004))
        yaw = random.uniform(0, 2 * np.pi) / 2
        # The capsule's axis turned level about x (pi / 2 + tilt), then yawed.
        roll = (np.pi / 2 + random.uniform(-0.1, 0.1)) / 2
        quat = [
            np.cos(yaw) * np.cos(roll),
            np.cos(yaw) * np.sin(roll),
            np.sin(yaw) * np.sin(roll),
            np.sin(yaw) * np.cos(roll),
        ]
        poses.append(
            np.array(
                [*random.uniform(-0.09, 0.09, 2), height, *quat, 0, 0, 0, 1, 0, 0, 0]
            )
        )
    return poses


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

        for qpos in random_poses(model, 300) + capsule_on_cap_poses(100):
            reference = mujoco.MjData(model)
            reference.qpos[:] = qpos
            mujoco.mj_forward(model, reference)
            expected = reference.contact[: reference.ncon]
            contact = forward(jnp.asarray(qpos))
            found = np.nonzero(np.asarray(contact.dist) < margin)[0]

            assert len(found) == len(expected)
            # Matched by position: where C 4 clips the capsule's line at a
            # cap's edge, its two contacts come in an order a rounding tie
            # decides (the clipped end is computed twice).
            positions = np.asarray(contact.pos)[found]
            matched = [
                found[np.argmin(np.linalg.norm(positions - c.pos, axis=1))]
                for c in expected
            ]
            for index, c in zip(matched, expected, strict=True):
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
    # Enough contacts, including the extra ones (C 3's tilts, C 4's clips).
    assert compared > 100
    assert extra > 20


# MuJoCo Warp computes in float32: depths to 1e-6 (2.4e-7 measured), points
# and normals to 2e-5 (4e-6 and 5e-6 measured; C's own normals still move by
# 5e-6 at 1e-15). On MuJoCo 3.15, without the patch Warp keeps only the first
# contact, so the count alone tells the two apart (31 of 300 poses differ).
# On MuJoCo 4.0 Warp's own convex collider clips as C 4 does: no patch.
WARP_CAPSULE_CYLINDER_TOLERANCES = {"dist": 1e-6, "pos": 2e-5, "frame": 2e-5}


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
        for qpos in random_poses(model, 300) + capsule_on_cap_poses(100):
            reference = mujoco.MjData(model)
            reference.qpos[:] = qpos
            mujoco.mj_forward(model, reference)
            expected = reference.contact[: reference.ncon]
            data.qpos.assign(qpos[None].astype(np.float32))
            mjw.forward(warp_model, data)
            count = int(data.nacon.numpy()[0])
            # Warp writes contacts from parallel threads; matched to C's by
            # position (and C 4's own order can hang on a rounding tie).
            found = {
                "dist": data.contact.dist.numpy()[:count],
                "pos": data.contact.pos.numpy()[:count],
                "frame": data.contact.frame.numpy()[:count],
            }

            assert count == len(expected)
            matched = [
                np.argmin(np.linalg.norm(found["pos"] - c.pos, axis=1))
                for c in expected
            ]
            for index, c in zip(matched, expected, strict=True):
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
