"""C MuJoCo's contacts for the capsule pairs, for MJX.

MJX (3.7 to 3.15, and 4.0.1) departs from C MuJoCo in four of the contact pairs
Gymnasium's models use; measured on random poses, every other pair they use
agrees to 1e-15:

- a capsule on a plane: with a pyramidal friction cone (Gymnasium's tasks all
  use one) the tangent frame's orientation changes the contact forces. Both
  take the first tangent along the capsule's axis projected on the plane, but
  MJX falls back to a fixed axis once that projection is shorter than 0.5
  (the capsule more than 60 degrees from the plane), while C MuJoCo keeps it
  unless it vanishes (shorter than mjMINVAL, 1e-15: then the x axis). Ant's
  legs often stand that steep, and one step moved velocities by up to 0.9.
- a sphere on a capsule, and two capsules: MJX's closest points on segments
  add 1e-6 to a denominator, which moves the contact's normal by up to 1e-4
  (sphere) and 7e-3 (capsules) on Humanoid-sized capsules. Humanoid's limbs
  touch each other, and one step then moved velocities by 2e-4.
- a capsule on a cylinder (Pusher's gripper on its object): MJX searches
  two contacts on signed distance functions; C MuJoCo has no collider for
  the pair and uses its convex one (exact penetration, then, with a positive
  margin, up to four more contacts found by tilting both geoms by 1e-3 rad).
  Their contacts differed by up to 0.4 in the normal and one Pusher step
  moved the object by up to 1.6 mm, about half of what it moved. The
  collider here follows C for a positive margin, as Pusher's (0.002 a geom).
  C MuJoCo 4 replaced the tilted search by clipping (mjc_multicontact): one
  contact, or two when the capsule lies within mjEDGE_TOL of a cap's plane.
  The collider follows the installed version's rule.

This is a deliberate workaround on MJX internals: it swaps these entries of
MJX's collider table while a task traces MJX's forward or step, so other
users of MJX in the process are untouched. Remove it once MJX follows C.
"""

import contextlib
from collections.abc import Callable, Iterator

import jax
import jax.numpy as jnp
import mujoco
from mujoco.mjx._src import collision_driver
from mujoco.mjx._src import math as mjx_math
from mujoco.mjx._src.collision_primitive import _plane_sphere, _sphere_sphere, collider
from mujoco.mjx._src.collision_types import Collision, GeomInfo
from mujoco.mjx._src.types import GeomType


@collider(ncon=2)
def plane_capsule(plane: GeomInfo, capsule: GeomInfo) -> Collision:
    """MJX's plane_capsule, with C MuJoCo's tangent: two contacts, one at each
    end of the capsule's segment."""
    normal, axis = plane.mat[:, 2], capsule.mat[:, 2]
    tangent, length = mjx_math.normalize_with_norm(
        axis - normal * jnp.dot(normal, axis)
    )
    tangent = jnp.where(length < mujoco.mjMINVAL, jnp.array([1.0, 0.0, 0.0]), tangent)
    frame = jnp.array([[normal, tangent, jnp.cross(normal, tangent)]])
    segment = axis * capsule.size[1]
    contacts = [
        _plane_sphere(normal, plane.pos, capsule.pos + end, capsule.size[0])
        for end in (segment, -segment)
    ]
    distance = jnp.stack([contact[0] for contact in contacts])
    position = jnp.stack([contact[1] for contact in contacts])
    return distance, position, jnp.concatenate([frame, frame])


def closest_point_on_segment(
    centre: jax.Array, half_axis: jax.Array, point: jax.Array
) -> jax.Array:
    """The point of the segment centre +- half_axis nearest to point."""
    position = jnp.dot(point - centre, half_axis) / jnp.dot(half_axis, half_axis)
    return centre + jnp.clip(position, -1.0, 1.0) * half_axis


def closest_points_between_segments(
    centre1: jax.Array, half_axis1: jax.Array, centre2: jax.Array, half_axis2: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """The nearest pair of points of two segments, centre +- half_axis each:
    the lines' nearest pair, clamped to the first segment, projected on the
    second and clamped, then projected back on the first (Ericson, Real-Time
    Collision Detection, 5.1.9). Parallel segments take the first one's
    centre."""
    square1 = jnp.dot(half_axis1, half_axis1)
    square2 = jnp.dot(half_axis2, half_axis2)
    cross = jnp.dot(half_axis1, half_axis2)
    offset = centre1 - centre2
    along1, along2 = jnp.dot(half_axis1, offset), jnp.dot(half_axis2, offset)
    determinant = square1 * square2 - cross * cross
    parallel = determinant < mujoco.mjMINVAL
    position1 = jnp.where(
        parallel,
        0.0,
        (cross * along2 - square2 * along1) / jnp.where(parallel, 1.0, determinant),
    )
    position1 = jnp.clip(position1, -1.0, 1.0)
    position2 = jnp.clip((cross * position1 + along2) / square2, -1.0, 1.0)
    position1 = jnp.clip((cross * position2 - along1) / square1, -1.0, 1.0)
    return centre1 + position1 * half_axis1, centre2 + position2 * half_axis2


@collider(ncon=1)
def sphere_capsule(sphere: GeomInfo, capsule: GeomInfo) -> Collision:
    """MJX's sphere_capsule, with the exact nearest point of the segment."""
    half_axis = capsule.mat[:, 2] * capsule.size[1]
    nearest = closest_point_on_segment(capsule.pos, half_axis, sphere.pos)
    distance, position, normal = _sphere_sphere(
        sphere.pos, sphere.size[0], nearest, capsule.size[0]
    )
    return distance, position, mjx_math.make_frame(normal)


@collider(ncon=1)
def capsule_capsule(capsule1: GeomInfo, capsule2: GeomInfo) -> Collision:
    """MJX's capsule_capsule, with the exact nearest points of the segments."""
    nearest1, nearest2 = closest_points_between_segments(
        capsule1.pos,
        capsule1.mat[:, 2] * capsule1.size[1],
        capsule2.pos,
        capsule2.mat[:, 2] * capsule2.size[1],
    )
    distance, position, normal = _sphere_sphere(
        nearest1, capsule1.size[0], nearest2, capsule2.size[0]
    )
    return distance, position, mjx_math.make_frame(normal)


# C MuJoCo's convex collider (mjc_Convex): the tilt of its search for more
# contacts, which is also the distance between distinct contacts relative to
# the smaller geom's bounding radius.
TILT = 1e-3
# Points on the great circle searched in _penetration, then bisection steps on
# the slope around the best one: 2 pi / 64 halved 60 times is below 1e-18 rad.
CIRCLE_POINTS, SEARCH_STEPS = 64, 60


def _norm(vector: jax.Array) -> jax.Array:
    """|vector|, with a zero gradient at zero instead of NaN."""
    square = jnp.dot(vector, vector)
    safe = jnp.where(square > 0, square, 1.0)
    return jnp.where(square > 0, jnp.sqrt(safe), 0.0)


def _local_penetration(capsule, cylinder) -> tuple[jax.Array, jax.Array, jax.Array]:
    """The exact penetration of a capsule into a cylinder, as C MuJoCo's EPA
    converges to it, in the cylinder's frame: the depth (negative apart), the
    normal from the capsule to the cylinder, and the capsule's deepest point.

    In the cylinder's frame (radius R, half height H), with the capsule's
    segment P, Q and radius r, the depth is the least over unit directions n
    of f(n) + r, f(n) = max(n.P, n.Q) + R |n_xy| + H |n_z|. Its minimum lies
    where one end of the segment decides f (the end against the cylinder's
    caps, side or rim, a closed form each) or on the circle n.(Q - P) = 0
    where both do (searched)."""
    radius, height = cylinder.size[0], cylinder.size[1]
    to_local = cylinder.mat.T
    centre = to_local @ (capsule.pos - cylinder.pos)
    half_axis = to_local @ capsule.mat[:, 2] * capsule.size[1]
    ends = jnp.stack([centre + half_axis, centre - half_axis])
    z = jnp.array([0.0, 0.0, 1.0])

    def f(n):
        return jnp.max(ends @ n) + radius * _norm(n[:2]) + height * jnp.abs(n[2])

    def end_directions(end):
        # The cylinder against the point -end: its caps, side and rims.
        point = -end
        across = _norm(point[:2])
        outward = jnp.where(
            across > 0, point[:2] / jnp.where(across > 0, across, 1.0), z[1:]
        )
        directions = [z, -z, jnp.append(outward, 0.0)]
        for sign in (1.0, -1.0):
            rim = jnp.array([across - radius, sign * point[2] - height])
            rim = jnp.where(jnp.all(rim > 0), rim / _norm(rim), jnp.ones(2) / 2**0.5)
            directions.append(jnp.append(rim[0] * outward, sign * rim[1]))
        return directions

    # The circle of directions normal to the segment: n = cos t a + sin t b.
    along = half_axis / _norm(half_axis)
    a = z - jnp.dot(z, along) * along
    a = jnp.where(_norm(a) > 1e-6, a, jnp.cross(along, jnp.array([1.0, 0.0, 0.0])))
    a = a / _norm(a)
    b = jnp.cross(along, a)

    def on_circle(angle):
        return jnp.cos(angle) * a + jnp.sin(angle) * b

    grid = jnp.arange(CIRCLE_POINTS) * (2 * jnp.pi / CIRCLE_POINTS)
    best = grid[jnp.argmin(jax.vmap(lambda t: f(on_circle(t)))(grid))]

    def slope(angle):
        # f on the circle is n.centre + R |n_xy| + H |n_z| (n.half_axis = 0).
        n = on_circle(angle)
        turn = -jnp.sin(angle) * a + jnp.cos(angle) * b
        across = _norm(n[:2])
        rise = n[2] * turn[2] / jnp.where(across > 0, across, 1.0)
        return turn @ centre - radius * rise + height * jnp.sign(n[2]) * turn[2]

    def bisect(_, bracket):
        # On the sign of the slope: float32 values of f are flat near the
        # least, to sqrt(eps) of the angle; the slope keeps eps.
        low, high = bracket
        middle = (low + high) / 2
        rising = slope(middle) > 0
        return jnp.where(rising, low, middle), jnp.where(rising, middle, high)

    step = 2 * jnp.pi / CIRCLE_POINTS
    low, high = jax.lax.fori_loop(0, SEARCH_STEPS, bisect, (best - step, best + step))
    flat = jnp.arctan2(-a[2], b[2])  # where the circle crosses n_z = 0
    circle = [on_circle((low + high) / 2), on_circle(flat), on_circle(flat + jnp.pi)]

    candidates = jnp.stack(end_directions(ends[0]) + end_directions(ends[1]) + circle)
    values = jax.vmap(f)(candidates)
    n = candidates[jnp.argmin(values)]
    least = jnp.min(values)
    depth = least + capsule.size[0]

    # The surfaces' deepest points x1 (capsule) and x2 (cylinder), x1 - x2 =
    # depth n. One end of the segment, or, normal to the segment, the
    # cylinder's rim point, side line or cap.
    tolerance = jnp.sqrt(jnp.finfo(n.dtype).eps)
    tops = ends @ n
    end = ends[jnp.argmax(tops)]
    across = _norm(n[:2])
    rim = jnp.append(
        -radius * n[:2] / jnp.where(across > 0, across, 1.0), -height * jnp.sign(n[2])
    )
    side, _ = closest_points_between_segments(
        centre - least * n,
        half_axis,
        jnp.append(rim[:2], 0.0),
        jnp.array([0.0, 0.0, height]),
    )
    cap = (
        closest_point_on_segment(centre, half_axis, jnp.zeros(3)) + capsule.size[0] * n
    )
    x1 = jnp.where(
        jnp.abs(tops[0] - tops[1]) > tolerance * _norm(half_axis),
        end + capsule.size[0] * n,
        jnp.where(
            across <= tolerance,
            cap,
            jnp.where(jnp.abs(n[2]) <= tolerance, side + depth * n, rim + depth * n),
        ),
    )
    return depth, n, x1


def _penetration(capsule, cylinder) -> tuple[jax.Array, jax.Array, jax.Array]:
    """_local_penetration in world coordinates: the distance (negative when
    the geoms overlap), the normal from the capsule to the cylinder and the
    midpoint of the two surfaces' deepest points."""
    depth, n, x1 = _local_penetration(capsule, cylinder)
    position = x1 - 0.5 * depth * n
    world = cylinder.mat
    return -depth, world @ n, cylinder.pos + world @ position


def _c_frame_axes(normal: jax.Array) -> tuple[jax.Array, jax.Array]:
    """The two tangents of C MuJoCo's mju_makeFrame for a unit normal."""
    tangent = jnp.where(
        jnp.abs(normal[1]) < 0.5, jnp.array([0.0, 1.0, 0.0]), jnp.array([0.0, 0.0, 1.0])
    )
    tangent = tangent - normal * jnp.dot(normal, tangent)
    tangent = tangent / _norm(tangent)
    return tangent, jnp.cross(normal, tangent)


def _capsule_cylinder(capsule, cylinder, margin, distinct):
    """C MuJoCo's mjc_Convex for a positive margin: the penetration, then
    tilting the capsule by +-TILT about each tangent of the first contact
    (and the cylinder back), each new contact kept if it lies farther than
    `distinct` from those kept, at the first one's depth."""
    dist, normal, pos = _penetration(capsule, cylinder)
    dists, normals, positions = [dist], [normal], [pos]
    kept = [dist < margin]
    for axis in _c_frame_axes(normal):
        for angle in (-TILT, TILT):
            turn = mjx_math.quat_to_mat(mjx_math.axis_angle_to_quat(axis, angle))
            tilted = [
                info.replace(
                    mat=rotation @ info.mat, pos=pos - rotation @ (pos - info.pos)
                )
                for info, rotation in ((capsule, turn), (cylinder, turn.T))
            ]
            new_dist, new_normal, new_pos = _penetration(*tilted)
            apart = jnp.all(
                jnp.array(
                    [
                        jnp.logical_not(was) | (_norm(new_pos - old) > distinct)
                        for was, old in zip(kept, positions, strict=True)
                    ]
                )
            )
            kept.append(kept[0] & (new_dist < margin) & apart)
            dists.append(dist)
            normals.append(new_normal)
            positions.append(new_pos)
    dists = jnp.where(jnp.array(kept), jnp.stack(dists), 1e10)
    frames = jax.vmap(mjx_math.make_frame)(jnp.stack(normals))
    return dists, jnp.stack(positions), frames


# C MuJoCo 4's multicontact (mjc_multicontact, engine_collision_gjk.c): an
# edge meets a face when their directions' cosine is below mjEDGE_TOL; a
# cylinder's cap is a regular 16-gon; clipping keeps points at most
# CLIP_SLOTS long (two ends, then one more a clipping edge at most).
EDGE_TOL = 0.0888
CAP_SIDES, CLIP_SLOTS = 16, 20


def _cap(radius, height, sign):
    """C's cylinderFace: the cap (sign 1 top, -1 bottom) as a 16-gon, in the
    cylinder's frame, its vertices turning clockwise seen from outside."""
    angle = jnp.arange(CAP_SIDES) * (2 * jnp.pi / CAP_SIDES)
    return jnp.stack(
        [
            jnp.cos(angle) * radius,
            -jnp.sin(angle) * radius * sign,
            jnp.full(CAP_SIDES, sign * height),
        ],
        axis=1,
    )


def _compact(points, keep):
    """The kept points first, in order, and their count."""
    slot = jnp.where(keep, jnp.cumsum(keep) - 1, points.shape[0])
    packed = jnp.zeros_like(points).at[slot].set(points, mode="drop")
    return packed[:CLIP_SLOTS], jnp.sum(keep)


def _clip(segment, cap, outward):
    """C's polygonClip of a segment (a two-point polygon) by each edge of
    the cap in turn (Sutherland-Hodgman), in C's order of points."""
    edges = jnp.roll(cap, -1, axis=0) - cap
    normals = jax.vmap(lambda e: jnp.cross(e, outward))(edges)
    normals = normals / jax.vmap(_norm)(normals)[:, None]

    def by_edge(polygon, edge):
        points, count = polygon
        corner, normal = edge
        index = jnp.arange(CLIP_SLOTS)
        p = points
        q = points[jnp.where(index < count - 1, index + 1, 0)]
        p_side, q_side = (p - corner) @ normal, (q - corner) @ normal
        p_in, q_in = p_side > -mujoco.mjMINVAL, q_side > -mujoco.mjMINVAL
        valid = index < count
        denominator = p_side - q_side
        t = p_side / jnp.where(denominator != 0, denominator, 1.0)
        crossing = valid & (p_in != q_in) & (denominator != 0) & (t >= 0) & (t <= 1)
        cut = p + t[:, None] * (q - p)
        candidates = jnp.stack([cut, q], axis=1).reshape(-1, 3)
        keep = jnp.stack([crossing, valid & q_in], axis=1).reshape(-1)
        return _compact(candidates, keep), None

    start = jnp.zeros((CLIP_SLOTS, 3), segment.dtype).at[:2].set(segment)
    (points, count), _ = jax.lax.scan(by_edge, (start, 2), (cap, normals))
    return points, count


def _capsule_cylinder_clipped(capsule, cylinder, margin, _):
    """C MuJoCo 4's mjc_Convex: the penetration, then, if the capsule lies
    along a cap it presses on (its axis within EDGE_TOL of the cap's plane),
    the capsule's line through its deepest point clipped to the cap: the
    clipped ends within half the margin of the cap, the two farthest apart
    when clipping left more, each a contact of its own depth."""
    radius, height = cylinder.size[0], cylinder.size[1]
    depth, n, deepest = _local_penetration(capsule, cylinder)
    world = cylinder.mat
    single_pos = cylinder.pos + world @ (deepest - 0.5 * depth * n)
    half_margin = 0.5 * margin

    # The cap the contact presses on: its outward normal is -n.
    sign = jnp.where(n[2] < 0, 1.0, -1.0)
    outward = jnp.array([0.0, 0.0, 1.0]) * sign
    cap = _cap(radius, height, sign)
    axis = cylinder.mat.T @ capsule.mat[:, 2]
    centre = cylinder.mat.T @ (capsule.pos - cylinder.pos)
    # C's line: through the deepest point pushed by half the margin.
    through = deepest + half_margin * n
    along = jnp.dot(through - centre, axis)
    segment = jnp.stack(
        [
            through - (along + capsule.size[1]) * axis,
            through + (capsule.size[1] - along) * axis,
        ]
    )
    points, count = _clip(segment, cap, outward)
    heights = (points - cap[0]) @ outward
    points, count = _compact(
        points, (jnp.arange(CLIP_SLOTS) < count) & (heights <= half_margin)
    )

    # More than two: the two farthest apart, first found first.
    gaps = jnp.sum((points[None] - points[:, None]) ** 2, axis=-1)
    index = jnp.arange(CLIP_SLOTS)
    valid = index < count
    pairs = valid[:, None] & valid[None] & (index[:, None] < index[None])
    best = jnp.argmax(jnp.where(pairs, gaps, -1.0).ravel())
    first = jnp.where(count > 2, best // CLIP_SLOTS, 0)
    second = jnp.where(count > 2, best % CLIP_SLOTS, 1)
    chosen = points[jnp.stack([first, second])]
    used = jnp.stack([count >= 1, count >= 2])

    heights = (chosen - cap[0]) @ outward
    on_cap = chosen - heights[:, None] * outward
    clipped_pos = (
        cylinder.pos + (world @ ((chosen + on_cap + half_margin * outward) / 2).T).T
    )
    clipped_dist = heights + half_margin

    clips = (
        (-depth < margin)
        & (jnp.abs(n[2]) > jnp.sqrt(jnp.finfo(n.dtype).eps))
        & (jnp.abs(axis[2]) < EDGE_TOL)
        & (count >= 1)
    )
    dists = jnp.where(
        clips,
        jnp.where(used, clipped_dist, 1e10),
        jnp.array([-depth, 1e10]),
    )
    positions = jnp.where(clips, clipped_pos, jnp.stack([single_pos, single_pos]))
    normal = jnp.where(clips, -world @ outward, world @ n)
    frame = mjx_math.make_frame(normal)
    pad = CAPSULE_CYLINDER_NCON - 2
    return (
        jnp.concatenate([jnp.where(dists < margin, dists, 1e10), jnp.full(pad, 1e10)]),
        jnp.concatenate([positions, jnp.zeros((pad, 3), positions.dtype)]),
        jnp.stack([frame] * CAPSULE_CYLINDER_NCON),
    )


# C MuJoCo 4 replaced the tilted search by clipping (at most two contacts).
CLIPS = mujoco.mj_version() >= 4_000_000
CAPSULE_CYLINDER_NCON = 2 if CLIPS else 5


def capsule_cylinder(m, d, _, geom: jax.Array) -> Collision:
    """MJX collider (capsule, cylinder) with the installed C MuJoCo's
    contacts: 5 slots a pair on MuJoCo 3, 2 on MuJoCo 4."""
    capsule_geom, cylinder_geom = geom.T
    infos = [
        GeomInfo(d.geom_xpos[g], d.geom_xmat[g], m.geom_size[g])
        for g in (capsule_geom, cylinder_geom)
    ]
    margin = m.geom_margin[capsule_geom] + m.geom_margin[cylinder_geom]
    distinct = TILT * jnp.minimum(
        m.geom_rbound[capsule_geom], m.geom_rbound[cylinder_geom]
    )
    pair: Callable[..., Collision] = (
        _capsule_cylinder_clipped if CLIPS else _capsule_cylinder
    )
    collision = jax.vmap(pair)(*infos, margin, distinct)
    return jax.tree_util.tree_map(jnp.concatenate, collision)


capsule_cylinder.ncon = CAPSULE_CYLINDER_NCON  # type: ignore[attr-defined]


C_COLLIDERS = {
    (GeomType.PLANE, GeomType.CAPSULE): plane_capsule,
    (GeomType.SPHERE, GeomType.CAPSULE): sphere_capsule,
    (GeomType.CAPSULE, GeomType.CAPSULE): capsule_capsule,
    (GeomType.CAPSULE, GeomType.CYLINDER): capsule_cylinder,
}


@contextlib.contextmanager
def c_contacts() -> Iterator[None]:
    """MJX's colliders with C MuJoCo's capsule contacts, while tracing."""
    table = collision_driver._COLLISION_FUNC
    mjx_colliders = {pair: table[pair] for pair in C_COLLIDERS}
    table.update(C_COLLIDERS)
    try:
        yield
    finally:
        table.update(mjx_colliders)
