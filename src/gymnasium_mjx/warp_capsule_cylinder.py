"""C MuJoCo's contacts for a capsule on a cylinder, as a MuJoCo Warp collider.

contact.py's capsule_cylinder in Warp kernel code, for warp_contact's
patch_warp_capsule_cylinder, which imports this module only for MuJoCo Warp
(it needs warp-lang). The penetration in closed form plus a search along one
circle of directions, then C's tilted search for more contacts.
"""

import warp as wp
from mujoco.mjx.third_party.mujoco_warp._src.collision_core import Geom, write_contact
from mujoco.mjx.third_party.mujoco_warp._src.math import (
    axis_angle_to_quat,
    closest_segment_point,
    closest_segment_to_segment_points,
    make_frame,
    quat_to_mat,
)
from mujoco.mjx.third_party.mujoco_warp._src.types import vec5

from gymnasium_mjx.contact import CIRCLE_POINTS, SEARCH_STEPS, TILT

TWO_PI = 6.283185307179586
# sqrt(float32 eps): within it, a support is taken as a whole feature.
FEATURE = 3.4526698e-4


@wp.func
def extent(n: wp.vec3, end0: wp.vec3, end1: wp.vec3, radius: float, height: float):
    """f(n) of contact._penetration, in the cylinder's frame."""
    across = wp.sqrt(n[0] * n[0] + n[1] * n[1])
    top = wp.max(wp.dot(n, end0), wp.dot(n, end1))
    return top + radius * across + height * wp.abs(n[2])


@wp.func
def better(
    n: wp.vec3,
    best: wp.vec3,
    least: float,
    end0: wp.vec3,
    end1: wp.vec3,
    radius: float,
    height: float,
):
    value = extent(n, end0, end1, radius, height)
    if value < least:
        return n, value
    return best, least


@wp.func
def against_end(
    end: wp.vec3,
    best: wp.vec3,
    least: float,
    end0: wp.vec3,
    end1: wp.vec3,
    radius: float,
    height: float,
):
    """The cylinder against the point -end: its caps, side and rims."""
    across = wp.sqrt(end[0] * end[0] + end[1] * end[1])
    outward = wp.vec2(0.0, 1.0)
    if across > 0.0:
        outward = wp.vec2(-end[0] / across, -end[1] / across)
    top = wp.vec3(0.0, 0.0, 1.0)
    best, least = better(top, best, least, end0, end1, radius, height)
    best, least = better(-top, best, least, end0, end1, radius, height)
    side = wp.vec3(outward[0], outward[1], 0.0)
    best, least = better(side, best, least, end0, end1, radius, height)
    for k in range(2):
        sign = 1.0 - 2.0 * float(k)
        rim = wp.vec2(across - radius, -sign * end[2] - height)
        if rim[0] > 0.0 and rim[1] > 0.0:
            rim = wp.normalize(rim)
        else:
            rim = wp.vec2(0.7071067811865476, 0.7071067811865476)
        n = wp.vec3(rim[0] * outward[0], rim[0] * outward[1], sign * rim[1])
        best, least = better(n, best, least, end0, end1, radius, height)
    return best, least


@wp.func
def on_circle(a: wp.vec3, b: wp.vec3, angle: float):
    return wp.cos(angle) * a + wp.sin(angle) * b


@wp.func
def circle_minimum(
    a: wp.vec3, b: wp.vec3, end0: wp.vec3, end1: wp.vec3, radius: float, height: float
):
    """The least of f on the circle cos t a + sin t b: a grid, then bisection
    on the slope around its best point (f is n.centre + R |n_xy| + H |n_z|
    there, with centre = (end0 + end1) / 2)."""
    step = TWO_PI / float(CIRCLE_POINTS)
    start = float(0.0)
    lowest = extent(a, end0, end1, radius, height)
    for i in range(CIRCLE_POINTS):
        value = extent(on_circle(a, b, float(i) * step), end0, end1, radius, height)
        if value < lowest:
            lowest = value
            start = float(i) * step
    centre = 0.5 * (end0 + end1)
    low = start - step
    high = start + step
    for _ in range(SEARCH_STEPS):
        middle = 0.5 * (low + high)
        n = on_circle(a, b, middle)
        turn = -wp.sin(middle) * a + wp.cos(middle) * b
        across = wp.sqrt(n[0] * n[0] + n[1] * n[1])
        rise = float(0.0)
        if across > 0.0:
            rise = n[2] * turn[2] / across
        slope = wp.dot(turn, centre) - radius * rise
        slope += height * wp.sign(n[2]) * turn[2]
        if slope > 0.0:
            high = middle
        else:
            low = middle
    return on_circle(a, b, 0.5 * (low + high))


@wp.func
def deepest_point(
    n: wp.vec3,
    least: float,
    end0: wp.vec3,
    end1: wp.vec3,
    capsule_radius: float,
    radius: float,
    height: float,
):
    """The capsule's deepest point x1 (x1 - x2 = depth n): one end of the
    segment, or, normal to the segment, against the cylinder's cap, side
    line or rim point."""
    depth = least + capsule_radius
    top0 = wp.dot(n, end0)
    top1 = wp.dot(n, end1)
    across = wp.sqrt(n[0] * n[0] + n[1] * n[1])
    rim = wp.vec3(0.0, 0.0, -height * wp.sign(n[2]))
    if across > 0.0:
        rim = wp.vec3(-radius * n[0] / across, -radius * n[1] / across, rim[2])
    x1 = rim + depth * n
    if wp.abs(top0 - top1) > FEATURE * wp.length(end0 - end1):
        end = end1
        if top0 > top1:
            end = end0
        x1 = end + capsule_radius * n
    elif across <= FEATURE:
        x1 = closest_segment_point(end0, end1, wp.vec3(0.0)) + capsule_radius * n
    elif wp.abs(n[2]) <= FEATURE:
        side, _ = closest_segment_to_segment_points(
            end0 - least * n,
            end1 - least * n,
            wp.vec3(rim[0], rim[1], -height),
            wp.vec3(rim[0], rim[1], height),
        )
        x1 = side + depth * n
    return x1


@wp.func
def penetration(capsule: Geom, cylinder: Geom):
    """contact._penetration: (dist, normal, pos) in the world frame."""
    radius = cylinder.size[0]
    height = cylinder.size[1]
    to_local = wp.transpose(cylinder.rot)
    centre = to_local @ (capsule.pos - cylinder.pos)
    axis = wp.vec3(capsule.rot[0, 2], capsule.rot[1, 2], capsule.rot[2, 2])
    half_axis = to_local @ axis * capsule.size[1]
    end0 = centre + half_axis
    end1 = centre - half_axis

    best = wp.vec3(0.0, 0.0, 1.0)
    least = extent(best, end0, end1, radius, height)
    best, least = against_end(end0, best, least, end0, end1, radius, height)
    best, least = against_end(end1, best, least, end0, end1, radius, height)

    along = wp.normalize(half_axis)
    a = wp.vec3(0.0, 0.0, 1.0) - along[2] * along
    if wp.length(a) <= 1e-6:
        a = wp.cross(along, wp.vec3(1.0, 0.0, 0.0))
    a = wp.normalize(a)
    b = wp.cross(along, a)
    n = circle_minimum(a, b, end0, end1, radius, height)
    best, least = better(n, best, least, end0, end1, radius, height)
    flat = wp.atan2(-a[2], b[2])  # where the circle crosses n_z = 0
    for k in range(2):
        n = on_circle(a, b, flat + float(k) * 3.141592653589793)
        best, least = better(n, best, least, end0, end1, radius, height)

    depth = least + capsule.size[0]
    x1 = deepest_point(best, least, end0, end1, capsule.size[0], radius, height)
    position = x1 - 0.5 * depth * best
    return -depth, cylinder.rot @ best, cylinder.pos + cylinder.rot @ position


@wp.func
def tilted(capsule: Geom, cylinder: Geom, origin: wp.vec3, axis: wp.vec3, angle: float):
    """The penetration with the capsule turned by angle about axis through
    origin, and the cylinder turned back."""
    turn = quat_to_mat(axis_angle_to_quat(axis, angle))
    back = wp.transpose(turn)
    capsule.rot = turn @ capsule.rot
    capsule.pos = origin - turn @ (origin - capsule.pos)
    cylinder.rot = back @ cylinder.rot
    cylinder.pos = origin - back @ (origin - cylinder.pos)
    return penetration(capsule, cylinder)


@wp.func
def tilted_contacts(
    capsule: Geom,
    cylinder: Geom,
    dist: float,
    normal: wp.vec3,
    pos: wp.vec3,
    margin: float,
):
    """C's search for more contacts: tilts of -TILT and TILT about each of
    mju_makeFrame's tangents. A contact is kept if the first one is and it
    lies farther than TILT times the smaller bounding radius from those kept.
    Returns the kept flags, positions and normals (rows)."""
    tangent = wp.vec3(0.0, 0.0, 1.0)
    if wp.abs(normal[1]) < 0.5:
        tangent = wp.vec3(0.0, 1.0, 0.0)
    tangent = wp.normalize(tangent - normal * wp.dot(normal, tangent))
    other = wp.cross(normal, tangent)
    capsule_bound = capsule.size[0] + capsule.size[1]
    cylinder_bound = wp.length(wp.vec2(cylinder.size[0], cylinder.size[1]))
    distinct = TILT * wp.min(capsule_bound, cylinder_bound)

    kept = wp.vec4i(0)
    points = wp.mat44(0.0)
    normals = wp.mat44(0.0)
    for k in range(4):
        axis = tangent
        if k >= 2:
            axis = other
        angle = TILT * (2.0 * float(k % 2) - 1.0)
        new_dist, new_normal, new_pos = tilted(capsule, cylinder, pos, axis, angle)
        apart = wp.length(new_pos - pos) > distinct
        for j in range(k):
            old = wp.vec3(points[j, 0], points[j, 1], points[j, 2])
            if kept[j] == 1 and wp.length(new_pos - old) <= distinct:
                apart = False
        if dist < margin and new_dist < margin and apart:
            kept[k] = 1
        for c in range(3):
            points[k, c] = new_pos[c]
            normals[k, c] = new_normal[c]
    return kept, points, normals


@wp.func
def capsule_cylinder_wrapper(
    # Data in:
    naconmax_in: int,
    # In:
    capsule: Geom,
    cylinder: Geom,
    worldid: int,
    margin: float,
    gap: float,
    condim: int,
    friction: vec5,
    solref: wp.vec2,
    solreffriction: wp.vec2,
    solimp: vec5,
    adhesion: float,
    geoms: wp.vec2i,
    pairid: wp.vec2i,
    # Data out:
    contact_dist_out: wp.array[float],
    contact_pos_out: wp.array[wp.vec3],
    contact_frame_out: wp.array[wp.mat33],
    contact_includemargin_out: wp.array[float],
    contact_friction_out: wp.array[vec5],
    contact_solref_out: wp.array[wp.vec2],
    contact_solreffriction_out: wp.array[wp.vec2],
    contact_solimp_out: wp.array[vec5],
    contact_dim_out: wp.array[int],
    contact_geom_out: wp.array[wp.vec2i],
    contact_efc_address_out: wp.array2d[int],
    contact_worldid_out: wp.array[int],
    contact_type_out: wp.array[int],
    contact_geomcollisionid_out: wp.array[int],
    contact_adhesion_out: wp.array[float],
    nacon_out: wp.array[int],
):
    """C MuJoCo's mjc_Convex for a capsule on a cylinder (positive margin):
    the first contact, then the kept tilted ones at the first one's depth."""
    dist, normal, pos = penetration(capsule, cylinder)
    kept, points, normals = tilted_contacts(
        capsule, cylinder, dist, normal, pos, margin
    )
    for k in range(5):
        # Row k - 1 of the tilted contacts; the first contact as row -1.
        row = wp.max(k - 1, 0)
        write = k == 0
        where = pos
        direction = normal
        if k > 0:
            write = kept[row] == 1
            where = wp.vec3(points[row, 0], points[row, 1], points[row, 2])
            direction = wp.vec3(normals[row, 0], normals[row, 1], normals[row, 2])
        if write:
            write_contact(
                naconmax_in,
                k,
                dist,
                where,
                make_frame(direction),
                margin,
                gap,
                condim,
                friction,
                solref,
                solreffriction,
                solimp,
                adhesion,
                geoms,
                pairid,
                worldid,
                contact_dist_out,
                contact_pos_out,
                contact_frame_out,
                contact_includemargin_out,
                contact_friction_out,
                contact_solref_out,
                contact_solreffriction_out,
                contact_solimp_out,
                contact_dim_out,
                contact_geom_out,
                contact_efc_address_out,
                contact_worldid_out,
                contact_type_out,
                contact_geomcollisionid_out,
                contact_adhesion_out,
                nacon_out,
            )
