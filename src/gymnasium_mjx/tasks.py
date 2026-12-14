"""Gymnasium's v5 MuJoCo tasks, stepped by MJX.

Each task loads Gymnasium's own model file unchanged (assets/, Gymnasium
1.2.0, MIT licence in LICENSES/Gymnasium.txt) and translates the step,
observation, reward, termination and reset of
gymnasium/envs/mujoco/<task>_v5.py, with the same defaults and the same
keyword arguments.

The random draws follow Gymnasium's distributions, not its generator's
stream: a reset is a sample of the same initial-state distribution.
"""

from typing import Any

import jax
import jax.numpy as jnp
from mujoco import mjx

from gymnasium_mjx.base import GymnasiumTask, cfrc_ext, derive_key


class InvertedPendulum(GymnasiumTask):
    """inverted_pendulum_v5.py: 1 per step while the pole stays within 0.2
    rad, ending when it leaves or the state is not finite."""

    xml_file = "inverted_pendulum.xml"
    frame_skip = 2

    def __init__(self, reset_noise_scale: float = 0.01, physics: str = "jax"):
        self.reset_noise_scale = reset_noise_scale
        super().__init__(physics)

    def initial_state(self, key):
        qpos_key = derive_key(key, "reset_qpos")
        qvel_key = derive_key(key, "reset_qvel")
        scale = self.reset_noise_scale
        qpos = self.init_qpos + self.uniform(qpos_key, scale, self.mj_model.nq)
        qvel = self.init_qvel + self.uniform(qvel_key, scale, self.mj_model.nv)
        return qpos, qvel

    def observe(self, data):
        return jnp.concatenate([data.qpos, data.qvel])

    def outcome(self, before, after, action):  # noqa: ARG002 (shared signature)
        observation = self.observe(after)
        terminated = ~jnp.all(jnp.isfinite(observation)) | (
            jnp.abs(observation[1]) > 0.2
        )
        reward = jnp.where(terminated, 0.0, 1.0)
        return reward, terminated, {"reward_survive": reward}


class InvertedDoublePendulum(GymnasiumTask):
    """inverted_double_pendulum_v5.py: an alive bonus less the tip's
    distance from upright and the joints' speed, ending when the tip falls
    to a height of 1."""

    xml_file = "inverted_double_pendulum.xml"
    frame_skip = 5

    def __init__(
        self,
        healthy_reward: float = 10.0,
        reset_noise_scale: float = 0.1,
        physics: str = "jax",
    ):
        self.healthy_reward = healthy_reward
        self.reset_noise_scale = reset_noise_scale
        super().__init__(physics)

    def initial_state(self, key):
        qpos_key = derive_key(key, "reset_qpos")
        qvel_key = derive_key(key, "reset_qvel")
        scale = self.reset_noise_scale
        qpos = self.init_qpos + self.uniform(qpos_key, scale, self.mj_model.nq)
        noise = jax.random.normal(qvel_key, (self.mj_model.nv,))
        return qpos, self.init_qvel + noise * scale

    def observe(self, data):
        return jnp.concatenate(
            [
                data.qpos[:1],
                jnp.sin(data.qpos[1:]),
                jnp.cos(data.qpos[1:]),
                jnp.clip(data.qvel, -10, 10),
                jnp.clip(data.qfrc_constraint, -10, 10)[:1],
            ]
        )

    def outcome(self, before, after, action):  # noqa: ARG002 (shared signature)
        x, _, y = after.site_xpos[0]
        terminated = y <= 1
        distance_penalty = 0.01 * x**2 + (y - 2) ** 2
        velocity_penalty = 1e-3 * after.qvel[1] ** 2 + 5e-3 * after.qvel[2] ** 2
        alive_bonus = jnp.where(terminated, 0.0, self.healthy_reward)
        reward = alive_bonus - distance_penalty - velocity_penalty
        terms = {
            "reward_survive": alive_bonus,
            "distance_penalty": -distance_penalty,
            "velocity_penalty": -velocity_penalty,
        }
        return reward, terminated, terms


class Reacher(GymnasiumTask):
    """reacher_v5.py: the fingertip's distance to a target, less the
    control's square; 50-step episodes, no termination."""

    xml_file = "reacher.xml"
    frame_skip = 2
    episode_length = 50

    def __init__(
        self,
        reward_dist_weight: float = 1.0,
        reward_control_weight: float = 1.0,
        physics: str = "jax",
    ):
        self.reward_dist_weight = reward_dist_weight
        self.reward_control_weight = reward_control_weight
        super().__init__(physics)
        self.fingertip = self.mj_model.body("fingertip").id
        self.target = self.mj_model.body("target").id

    def initial_state(self, key):
        qpos_key = derive_key(key, "reset_qpos")
        qpos = self.init_qpos + self.uniform(qpos_key, 0.1, self.mj_model.nq)
        # Gymnasium redraws the goal uniformly in [-0.2, 0.2]^2 until it
        # lies inside the disc of radius 0.2: uniform in that disc, drawn
        # here by its radius and angle.
        radius_draw, angle_draw = jax.random.uniform(
            derive_key(key, "reset_goal"), (2,)
        )
        radius = 0.2 * jnp.sqrt(radius_draw)
        angle = 2 * jnp.pi * angle_draw
        goal = radius * jnp.array([jnp.cos(angle), jnp.sin(angle)])
        qpos = qpos.at[-2:].set(goal)
        qvel_key = derive_key(key, "reset_qvel")
        qvel = self.init_qvel + self.uniform(qvel_key, 0.005, self.mj_model.nv)
        return qpos, qvel.at[-2:].set(0.0)

    def fingertip_to_target(self, data: mjx.Data) -> jax.Array:
        # Gymnasium's get_body_com reads the body frame's position, xpos.
        return data.xpos[self.fingertip] - data.xpos[self.target]

    def observe(self, data):
        theta = data.qpos[:2]
        return jnp.concatenate(
            [
                jnp.cos(theta),
                jnp.sin(theta),
                data.qpos[2:],
                data.qvel[:2],
                self.fingertip_to_target(data)[:2],
            ]
        )

    def outcome(self, before, after, action):  # noqa: ARG002 (shared signature)
        reward_dist = -jnp.linalg.norm(self.fingertip_to_target(after))
        reward_dist = reward_dist * self.reward_dist_weight
        reward_ctrl = -jnp.sum(jnp.square(action)) * self.reward_control_weight
        terms = {"reward_dist": reward_dist, "reward_ctrl": reward_ctrl}
        return reward_dist + reward_ctrl, jnp.array(False), terms


class ForwardTask(GymnasiumTask):
    """What Swimmer, HalfCheetah, Hopper and Walker2d share: the speed of
    qpos[0] over the step, less a control cost, and an observation of the
    positions after the first excluded ones, then the velocities."""

    excluded_positions = 1
    clip_velocity = False
    normal_velocity_noise = False

    def __init__(
        self,
        forward_reward_weight: float,
        ctrl_cost_weight: float,
        reset_noise_scale: float,
        exclude_current_positions_from_observation: bool,
        physics: str,
    ):
        self.forward_reward_weight = forward_reward_weight
        self.ctrl_cost_weight = ctrl_cost_weight
        self.reset_noise_scale = reset_noise_scale
        self.exclude_positions = exclude_current_positions_from_observation
        super().__init__(physics)

    def initial_state(self, key):
        qpos_key = derive_key(key, "reset_qpos")
        qvel_key = derive_key(key, "reset_qvel")
        scale = self.reset_noise_scale
        qpos = self.init_qpos + self.uniform(qpos_key, scale, self.mj_model.nq)
        if self.normal_velocity_noise:
            noise = scale * jax.random.normal(qvel_key, (self.mj_model.nv,))
        else:
            noise = self.uniform(qvel_key, scale, self.mj_model.nv)
        return qpos, self.init_qvel + noise

    def observe(self, data):
        position = data.qpos
        if self.exclude_positions:
            position = position[self.excluded_positions :]
        velocity = jnp.clip(data.qvel, -10, 10) if self.clip_velocity else data.qvel
        return jnp.concatenate([position, velocity])

    def forward_terms(self, before, after, action) -> dict[str, jax.Array]:
        x_velocity = (after.qpos[0] - before.qpos[0]) / self.dt
        ctrl_cost = self.ctrl_cost_weight * jnp.sum(jnp.square(action))
        return {
            "reward_forward": self.forward_reward_weight * x_velocity,
            "reward_ctrl": -ctrl_cost,
        }

    def outcome(self, before, after, action):
        terms = self.forward_terms(before, after, action)
        reward = terms["reward_forward"] + terms["reward_ctrl"]
        return reward, jnp.array(False), terms


class Swimmer(ForwardTask):
    """swimmer_v5.py: no termination; the observation leaves out x and y."""

    xml_file = "swimmer.xml"
    frame_skip = 4
    excluded_positions = 2

    def __init__(
        self,
        forward_reward_weight: float = 1.0,
        ctrl_cost_weight: float = 1e-4,
        reset_noise_scale: float = 0.1,
        exclude_current_positions_from_observation: bool = True,
        physics: str = "jax",
    ):
        super().__init__(
            forward_reward_weight,
            ctrl_cost_weight,
            reset_noise_scale,
            exclude_current_positions_from_observation,
            physics,
        )


class HalfCheetah(ForwardTask):
    """half_cheetah_v5.py: no termination; normal velocity noise at reset."""

    xml_file = "half_cheetah.xml"
    frame_skip = 5
    normal_velocity_noise = True

    def __init__(
        self,
        forward_reward_weight: float = 1.0,
        ctrl_cost_weight: float = 0.1,
        reset_noise_scale: float = 0.1,
        exclude_current_positions_from_observation: bool = True,
        physics: str = "jax",
    ):
        super().__init__(
            forward_reward_weight,
            ctrl_cost_weight,
            reset_noise_scale,
            exclude_current_positions_from_observation,
            physics,
        )


class HealthyForwardTask(ForwardTask):
    """Hopper and Walker2d: a reward for staying healthy, and the episode
    ends when the body is not (unless terminate_when_unhealthy is False).
    Velocities are clipped to 10 in the observation."""

    clip_velocity = True

    def __init__(
        self,
        healthy_reward: float,
        terminate_when_unhealthy: bool,
        healthy_z_range: tuple[float, float],
        healthy_angle_range: tuple[float, float],
        **forward: Any,
    ):
        self.healthy_reward = healthy_reward
        self.terminate_when_unhealthy = terminate_when_unhealthy
        self.healthy_z_range = healthy_z_range
        self.healthy_angle_range = healthy_angle_range
        super().__init__(**forward)

    def is_healthy(self, data: mjx.Data) -> jax.Array:
        z, angle = data.qpos[1], data.qpos[2]
        min_z, max_z = self.healthy_z_range
        min_angle, max_angle = self.healthy_angle_range
        return (min_z < z) & (z < max_z) & (min_angle < angle) & (angle < max_angle)

    def outcome(self, before, after, action):
        terms = self.forward_terms(before, after, action)
        healthy = self.is_healthy(after)
        terms["reward_survive"] = jnp.where(healthy, self.healthy_reward, 0.0)
        reward = (
            terms["reward_forward"] + terms["reward_survive"] + terms["reward_ctrl"]
        )
        terminated = ~healthy & self.terminate_when_unhealthy
        return reward, terminated, terms


class Hopper(HealthyForwardTask):
    """hopper_v5.py: healthy while z > 0.7, the torso's angle within 0.2,
    and every other state entry within 100."""

    xml_file = "hopper.xml"
    frame_skip = 4

    def __init__(
        self,
        forward_reward_weight: float = 1.0,
        ctrl_cost_weight: float = 1e-3,
        healthy_reward: float = 1.0,
        terminate_when_unhealthy: bool = True,
        healthy_state_range: tuple[float, float] = (-100.0, 100.0),
        healthy_z_range: tuple[float, float] = (0.7, float("inf")),
        healthy_angle_range: tuple[float, float] = (-0.2, 0.2),
        reset_noise_scale: float = 5e-3,
        exclude_current_positions_from_observation: bool = True,
        physics: str = "jax",
    ):
        self.healthy_state_range = healthy_state_range
        super().__init__(
            healthy_reward,
            terminate_when_unhealthy,
            healthy_z_range,
            healthy_angle_range,
            forward_reward_weight=forward_reward_weight,
            ctrl_cost_weight=ctrl_cost_weight,
            reset_noise_scale=reset_noise_scale,
            exclude_current_positions_from_observation=exclude_current_positions_from_observation,
            physics=physics,
        )

    def is_healthy(self, data):
        # Gymnasium's state_vector()[2:]: qpos then qvel, less x and z.
        state = jnp.concatenate([data.qpos, data.qvel])[2:]
        min_state, max_state = self.healthy_state_range
        in_range = jnp.all((min_state < state) & (state < max_state))
        return in_range & super().is_healthy(data)


class Walker2d(HealthyForwardTask):
    """walker2d_v5.py (its v5 model: both feet with friction 1.9): healthy
    while 0.8 < z < 2 and the torso's angle is within 1."""

    xml_file = "walker2d_v5.xml"
    frame_skip = 4

    def __init__(
        self,
        forward_reward_weight: float = 1.0,
        ctrl_cost_weight: float = 1e-3,
        healthy_reward: float = 1.0,
        terminate_when_unhealthy: bool = True,
        healthy_z_range: tuple[float, float] = (0.8, 2.0),
        healthy_angle_range: tuple[float, float] = (-1.0, 1.0),
        reset_noise_scale: float = 5e-3,
        exclude_current_positions_from_observation: bool = True,
        physics: str = "jax",
    ):
        super().__init__(
            healthy_reward,
            terminate_when_unhealthy,
            healthy_z_range,
            healthy_angle_range,
            forward_reward_weight=forward_reward_weight,
            ctrl_cost_weight=ctrl_cost_weight,
            reset_noise_scale=reset_noise_scale,
            exclude_current_positions_from_observation=exclude_current_positions_from_observation,
            physics=physics,
        )


class Pusher(GymnasiumTask):
    """pusher_v5.py (its v5 model): bring the object to the goal at the
    origin with the arm's tip; 100-step episodes, no termination."""

    xml_file = "pusher_v5.xml"
    frame_skip = 5
    episode_length = 100

    def __init__(
        self,
        reward_near_weight: float = 0.5,
        reward_dist_weight: float = 1.0,
        reward_control_weight: float = 0.1,
        physics: str = "jax",
    ):
        self.reward_near_weight = reward_near_weight
        self.reward_dist_weight = reward_dist_weight
        self.reward_control_weight = reward_control_weight
        super().__init__(physics)
        self.tips_arm = self.mj_model.body("tips_arm").id
        self.object = self.mj_model.body("object").id
        self.goal = self.mj_model.body("goal").id

    def initial_state(self, key):
        object_key = derive_key(key, "reset_object")
        low, high = jnp.array([-0.3, -0.2]), jnp.array([0.0, 0.2])

        def draw(state):
            attempt, _ = state
            attempt_key = jax.random.fold_in(object_key, attempt)
            place = jax.random.uniform(attempt_key, (2,), minval=low, maxval=high)
            return attempt + 1, place

        def too_close(state):
            return jnp.linalg.norm(state[1]) <= 0.17

        # Gymnasium redraws the object's place until it is more than 0.17
        # from the goal at the origin; the arm starts unperturbed.
        _, place = jax.lax.while_loop(too_close, draw, (0, jnp.zeros(2)))
        qpos = self.init_qpos.at[-4:-2].set(place).at[-2:].set(0.0)
        qvel_key = derive_key(key, "reset_qvel")
        qvel = self.init_qvel + self.uniform(qvel_key, 0.005, self.mj_model.nv)
        return qpos, qvel.at[-4:].set(0.0)

    def observe(self, data):
        return jnp.concatenate(
            [
                data.qpos[:7],
                data.qvel[:7],
                data.xpos[self.tips_arm],
                data.xpos[self.object],
                data.xpos[self.goal],
            ]
        )

    def outcome(self, before, after, action):  # noqa: ARG002 (shared signature)
        to_arm = after.xpos[self.object] - after.xpos[self.tips_arm]
        to_goal = after.xpos[self.object] - after.xpos[self.goal]
        terms = {
            "reward_dist": -jnp.linalg.norm(to_goal) * self.reward_dist_weight,
            "reward_ctrl": -jnp.sum(jnp.square(action)) * self.reward_control_weight,
            "reward_near": -jnp.linalg.norm(to_arm) * self.reward_near_weight,
        }
        reward = terms["reward_dist"] + terms["reward_ctrl"] + terms["reward_near"]
        return reward, jnp.array(False), terms


class Ant(GymnasiumTask):
    """ant_v5.py: the main body's x speed and a healthy reward, less the
    control cost and the cost of the contact forces clipped to [-1, 1];
    healthy while the state is finite and 0.2 <= z <= 1. The observation
    ends with those clipped forces."""

    xml_file = "ant.xml"
    frame_skip = 5
    contact_forces = True
    steep_capsules_on_plane = True

    def __init__(
        self,
        forward_reward_weight: float = 1.0,
        ctrl_cost_weight: float = 0.5,
        contact_cost_weight: float = 5e-4,
        healthy_reward: float = 1.0,
        main_body: int | str = 1,
        terminate_when_unhealthy: bool = True,
        healthy_z_range: tuple[float, float] = (0.2, 1.0),
        contact_force_range: tuple[float, float] = (-1.0, 1.0),
        reset_noise_scale: float = 0.1,
        exclude_current_positions_from_observation: bool = True,
        include_cfrc_ext_in_observation: bool = True,
        physics: str = "jax",
    ):
        self.forward_reward_weight = forward_reward_weight
        self.ctrl_cost_weight = ctrl_cost_weight
        self.contact_cost_weight = contact_cost_weight
        self.healthy_reward = healthy_reward
        self.terminate_when_unhealthy = terminate_when_unhealthy
        self.healthy_z_range = healthy_z_range
        self.contact_force_range = contact_force_range
        self.reset_noise_scale = reset_noise_scale
        self.exclude_positions = exclude_current_positions_from_observation
        self.include_contact_forces = include_cfrc_ext_in_observation
        super().__init__(physics)
        self.main_body = self.mj_model.body(main_body).id

    def initial_state(self, key):
        qpos_key = derive_key(key, "reset_qpos")
        qvel_key = derive_key(key, "reset_qvel")
        scale = self.reset_noise_scale
        qpos = self.init_qpos + self.uniform(qpos_key, scale, self.mj_model.nq)
        noise = scale * jax.random.normal(qvel_key, (self.mj_model.nv,))
        return qpos, self.init_qvel + noise

    def clipped_contact_forces(self, data: mjx.Data) -> jax.Array:
        return jnp.clip(cfrc_ext(data), *self.contact_force_range)

    def observe(self, data):
        position = data.qpos[2:] if self.exclude_positions else data.qpos
        parts = [position, data.qvel]
        if self.include_contact_forces:
            parts.append(self.clipped_contact_forces(data)[1:].ravel())
        return jnp.concatenate(parts)

    def outcome(self, before, after, action):
        x_before = before.xpos[self.main_body, 0]
        x_after = after.xpos[self.main_body, 0]
        x_velocity = (x_after - x_before) / self.dt
        z = after.qpos[2]
        min_z, max_z = self.healthy_z_range
        state = jnp.concatenate([after.qpos, after.qvel])
        healthy = jnp.all(jnp.isfinite(state)) & (min_z <= z) & (z <= max_z)
        forces = self.clipped_contact_forces(after)
        terms = {
            "reward_forward": self.forward_reward_weight * x_velocity,
            "reward_ctrl": -self.ctrl_cost_weight * jnp.sum(jnp.square(action)),
            "reward_contact": -self.contact_cost_weight * jnp.sum(jnp.square(forces)),
            "reward_survive": jnp.where(healthy, self.healthy_reward, 0.0),
        }
        reward = (
            terms["reward_forward"]
            + terms["reward_survive"]
            + terms["reward_ctrl"]
            + terms["reward_contact"]
        )
        terminated = ~healthy & self.terminate_when_unhealthy
        return reward, terminated, terms


class HumanoidTask(GymnasiumTask):
    """What Humanoid and HumanoidStandup share: the reset, the observation
    (positions, velocities, then the bodies' inertia, velocity, actuator
    forces and contact forces), and costs on the control and on the contact
    forces. Their models ask for the PGS solver, which MJX lacks; they run
    with Newton's (see GymnasiumTask)."""

    frame_skip = 5
    contact_forces = True

    def __init__(
        self,
        ctrl_cost_weight: float,
        reset_noise_scale: float,
        exclude_current_positions_from_observation: bool,
        include_cinert_in_observation: bool,
        include_cvel_in_observation: bool,
        include_qfrc_actuator_in_observation: bool,
        include_cfrc_ext_in_observation: bool,
        physics: str,
    ):
        self.ctrl_cost_weight = ctrl_cost_weight
        self.reset_noise_scale = reset_noise_scale
        self.exclude_positions = exclude_current_positions_from_observation
        self.include_cinert = include_cinert_in_observation
        self.include_cvel = include_cvel_in_observation
        self.include_qfrc_actuator = include_qfrc_actuator_in_observation
        self.include_contact_forces = include_cfrc_ext_in_observation
        super().__init__(physics)

    def initial_state(self, key):
        qpos_key = derive_key(key, "reset_qpos")
        qvel_key = derive_key(key, "reset_qvel")
        scale = self.reset_noise_scale
        qpos = self.init_qpos + self.uniform(qpos_key, scale, self.mj_model.nq)
        qvel = self.init_qvel + self.uniform(qvel_key, scale, self.mj_model.nv)
        return qpos, qvel

    def observe(self, data):
        position = data.qpos[2:] if self.exclude_positions else data.qpos
        parts = [position, data.qvel]
        if self.include_cinert:
            parts.append(data.cinert[1:].ravel())
        if self.include_cvel:
            parts.append(data.cvel[1:].ravel())
        if self.include_qfrc_actuator:
            # Leaves out the free joint's six entries.
            parts.append(data.qfrc_actuator[6:])
        if self.include_contact_forces:
            parts.append(cfrc_ext(data)[1:].ravel())
        return jnp.concatenate(parts)

    def control_cost(self, data: mjx.Data) -> jax.Array:
        # Gymnasium reads the control from data.ctrl, which holds the action.
        return self.ctrl_cost_weight * jnp.sum(jnp.square(data.ctrl))

    def contact_cost(
        self, data: mjx.Data, weight: float, cost_range: tuple[float, float]
    ) -> jax.Array:
        return jnp.clip(weight * jnp.sum(jnp.square(cfrc_ext(data))), *cost_range)


class Humanoid(HumanoidTask):
    """humanoid_v5.py: the speed of the centre of mass and a healthy reward,
    less the control and contact costs; healthy while 1 < z < 2."""

    xml_file = "humanoid.xml"

    def __init__(
        self,
        forward_reward_weight: float = 1.25,
        ctrl_cost_weight: float = 0.1,
        contact_cost_weight: float = 5e-7,
        contact_cost_range: tuple[float, float] = (-float("inf"), 10.0),
        healthy_reward: float = 5.0,
        terminate_when_unhealthy: bool = True,
        healthy_z_range: tuple[float, float] = (1.0, 2.0),
        reset_noise_scale: float = 1e-2,
        exclude_current_positions_from_observation: bool = True,
        include_cinert_in_observation: bool = True,
        include_cvel_in_observation: bool = True,
        include_qfrc_actuator_in_observation: bool = True,
        include_cfrc_ext_in_observation: bool = True,
        physics: str = "jax",
    ):
        self.forward_reward_weight = forward_reward_weight
        self.contact_cost_weight = contact_cost_weight
        self.contact_cost_range = contact_cost_range
        self.healthy_reward = healthy_reward
        self.terminate_when_unhealthy = terminate_when_unhealthy
        self.healthy_z_range = healthy_z_range
        super().__init__(
            ctrl_cost_weight,
            reset_noise_scale,
            exclude_current_positions_from_observation,
            include_cinert_in_observation,
            include_cvel_in_observation,
            include_qfrc_actuator_in_observation,
            include_cfrc_ext_in_observation,
            physics,
        )
        mass = jnp.asarray(self.mj_model.body_mass)
        self.mass_share = mass / jnp.sum(mass)

    def mass_centre(self, data: mjx.Data) -> jax.Array:
        return (self.mass_share @ data.xipos)[:2]

    def outcome(self, before, after, action):  # noqa: ARG002 (shared signature)
        velocity = (self.mass_centre(after) - self.mass_centre(before)) / self.dt
        z = after.qpos[2]
        min_z, max_z = self.healthy_z_range
        healthy = (min_z < z) & (z < max_z)
        contact_cost = self.contact_cost(
            after, self.contact_cost_weight, self.contact_cost_range
        )
        terms = {
            "reward_survive": jnp.where(healthy, self.healthy_reward, 0.0),
            "reward_forward": self.forward_reward_weight * velocity[0],
            "reward_ctrl": -self.control_cost(after),
            "reward_contact": -contact_cost,
        }
        reward = (
            terms["reward_forward"]
            + terms["reward_survive"]
            + terms["reward_ctrl"]
            + terms["reward_contact"]
        )
        terminated = ~healthy & self.terminate_when_unhealthy
        return reward, terminated, terms


class HumanoidStandup(HumanoidTask):
    """humanoidstandup_v5.py: the torso's height over the physics time step,
    plus 1, less the control and impact costs; no termination."""

    xml_file = "humanoidstandup.xml"

    def __init__(
        self,
        uph_cost_weight: float = 1.0,
        ctrl_cost_weight: float = 0.1,
        impact_cost_weight: float = 0.5e-6,
        impact_cost_range: tuple[float, float] = (-float("inf"), 10.0),
        reset_noise_scale: float = 1e-2,
        exclude_current_positions_from_observation: bool = True,
        include_cinert_in_observation: bool = True,
        include_cvel_in_observation: bool = True,
        include_qfrc_actuator_in_observation: bool = True,
        include_cfrc_ext_in_observation: bool = True,
        physics: str = "jax",
    ):
        # Gymnasium takes uph_cost_weight but its reward never reads it; kept
        # so that its keyword arguments work here too.
        self.uph_cost_weight = uph_cost_weight
        self.impact_cost_weight = impact_cost_weight
        self.impact_cost_range = impact_cost_range
        super().__init__(
            ctrl_cost_weight,
            reset_noise_scale,
            exclude_current_positions_from_observation,
            include_cinert_in_observation,
            include_cvel_in_observation,
            include_qfrc_actuator_in_observation,
            include_cfrc_ext_in_observation,
            physics,
        )

    def outcome(self, before, after, action):  # noqa: ARG002 (shared signature)
        impact_cost = self.contact_cost(
            after, self.impact_cost_weight, self.impact_cost_range
        )
        terms = {
            "reward_linup": after.qpos[2] / self.sim_dt,
            "reward_quadctrl": -self.control_cost(after),
            "reward_impact": -impact_cost,
        }
        reward = (
            terms["reward_linup"]
            + terms["reward_quadctrl"]
            + terms["reward_impact"]
            + 1
        )
        return reward, jnp.array(False), terms


#: Each task by its Gymnasium id.
TASKS: dict[str, type[GymnasiumTask]] = {
    "InvertedPendulum-v5": InvertedPendulum,
    "InvertedDoublePendulum-v5": InvertedDoublePendulum,
    "Reacher-v5": Reacher,
    "Swimmer-v5": Swimmer,
    "HalfCheetah-v5": HalfCheetah,
    "Hopper-v5": Hopper,
    "Walker2d-v5": Walker2d,
    "Pusher-v5": Pusher,
    "Ant-v5": Ant,
    "Humanoid-v5": Humanoid,
    "HumanoidStandup-v5": HumanoidStandup,
}


def make(
    task_id: str,
    physics: str = "jax",
    warp_constraint_rows: int | None = None,
    **kwargs: Any,
) -> GymnasiumTask:
    """The task of a Gymnasium id, such as "Reacher-v5"; keywords are the
    Gymnasium task's own (``reset_noise_scale``, ...). On MuJoCo Warp,
    ``warp_constraint_rows`` gives each world more constraint rows than the
    task can reach (its ``warp_constraint_rows``), never fewer."""
    task = TASKS.get(task_id)
    if task is None:
        raise ValueError(f"No MuJoCo task {task_id!r}; known: {sorted(TASKS)}.")
    env = task(physics=physics, **kwargs)
    if warp_constraint_rows is not None:
        if env.warp_constraint_rows is None:
            raise ValueError(
                "warp_constraint_rows sizes MuJoCo Warp's constraint rows; with"
                f" physics={physics!r} it has no effect. Use physics='warp'."
            )
        if warp_constraint_rows < env.warp_constraint_rows:
            raise ValueError(
                f"{task_id} on MuJoCo Warp can reach {env.warp_constraint_rows}"
                f" constraint rows a world; warp_constraint_rows="
                f"{warp_constraint_rows} would drop some. Give at least"
                f" {env.warp_constraint_rows}."
            )
        env.warp_constraint_rows = warp_constraint_rows
    return env
