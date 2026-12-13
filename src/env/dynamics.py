import math

import chex
import equinox
import jax
from jax import numpy as jnp


class VehicleParams(equinox.Module):
    meters_per_unit: float = 4.0
    gravity: float = 9.81

    mass: float = 1200.0
    yaw_inertia: float = 1500.0
    l_front: float = 1.2
    l_rear: float = 1.4

    cornering_stiffness_front: float = 80_000.0
    cornering_stiffness_rear: float = 90_000.0
    friction_coeff: float = 0.9
    rolling_resistance: float = 0.015
    drag_coeff: float = 0.4
    stop_speed: float = 0.1

    max_accel: float = 3.0
    max_brake: float = 7.0
    max_speed: float = 10.0
    max_reverse_speed: float = 2.0
    max_steer: float = 0.5
    max_steer_rate: float = 2.0

    blend_speed_low: float = 3.0
    blend_speed_high: float = 5.0

    max_substep: float = 0.01

    @property
    def wheelbase(self) -> float:
        return self.l_front + self.l_rear

    def num_substeps(self, dt: float) -> int:
        return max(1, math.ceil(dt / self.max_substep - 1e-9))


class VehicleState(equinox.Module):
    yaw: chex.Array
    v_x: chex.Array
    v_y: chex.Array
    yaw_rate: chex.Array
    steer: chex.Array

    @staticmethod
    def at_rest(yaw: chex.Array) -> "VehicleState":
        zero = jnp.zeros((), dtype=jnp.float32)
        return VehicleState(
            yaw=jnp.asarray(yaw, dtype=jnp.float32),
            v_x=zero,
            v_y=zero,
            yaw_rate=zero,
            steer=zero,
        )


def heading_vector(yaw: chex.Array) -> chex.Array:
    return jnp.stack([jnp.cos(yaw), jnp.sin(yaw)])


def body_to_world(vec: chex.Array, yaw: chex.Array) -> chex.Array:
    c, s = jnp.cos(yaw), jnp.sin(yaw)
    return jnp.stack([c * vec[..., 0] - s * vec[..., 1], s * vec[..., 0] + c * vec[..., 1]], axis=-1)


def world_to_body(vec: chex.Array, yaw: chex.Array) -> chex.Array:
    c, s = jnp.cos(yaw), jnp.sin(yaw)
    return jnp.stack([c * vec[..., 0] + s * vec[..., 1], -s * vec[..., 0] + c * vec[..., 1]], axis=-1)


def wrap_angle(angle: chex.Array) -> chex.Array:
    return jnp.mod(angle + jnp.pi, 2.0 * jnp.pi) - jnp.pi


def action_to_commands(action: chex.Array, p: VehicleParams):
    action = jnp.clip(action, -1.0, 1.0)
    accel = jnp.where(action[0] >= 0.0, action[0] * p.max_accel, action[0] * p.max_brake)
    steer = action[1] * p.max_steer
    return accel, steer


def tyre_lateral_force(slip: chex.Array, stiffness: float, normal_load: float, mu: float):
    f_max = mu * normal_load
    return f_max * jnp.tanh(stiffness * slip / f_max)


def longitudinal_force(v_x: chex.Array, accel_cmd: chex.Array, p: VehicleParams):
    m, g = p.mass, p.gravity
    traction = jnp.clip(m * accel_cmd, -p.friction_coeff * m * g, p.friction_coeff * m * g)
    rolling = p.rolling_resistance * m * g * jnp.tanh(v_x / p.stop_speed)
    drag = p.drag_coeff * v_x * jnp.abs(v_x)
    return traction - rolling - drag


def _substep(pos, kin: VehicleState, accel_cmd, steer_cmd, h: float, p: VehicleParams):
    m, L = p.mass, p.wheelbase

    steer = kin.steer + jnp.clip(steer_cmd - kin.steer, -p.max_steer_rate * h, p.max_steer_rate * h)

    f_x = longitudinal_force(kin.v_x, accel_cmd, p)
    v_x, v_y, r = kin.v_x, kin.v_y, kin.yaw_rate

    load_front = m * p.gravity * p.l_rear / L
    load_rear = m * p.gravity * p.l_front / L
    alpha_f = steer - jnp.arctan2(v_y + p.l_front * r, v_x)
    alpha_r = -jnp.arctan2(v_y - p.l_rear * r, v_x)
    f_yf = tyre_lateral_force(alpha_f, p.cornering_stiffness_front, load_front, p.friction_coeff)
    f_yr = tyre_lateral_force(alpha_r, p.cornering_stiffness_rear, load_rear, p.friction_coeff)

    dv_x = (f_x - f_yf * jnp.sin(steer)) / m + v_y * r
    dv_y = (f_yf * jnp.cos(steer) + f_yr) / m - v_x * r
    dr = (p.l_front * f_yf * jnp.cos(steer) - p.l_rear * f_yr) / p.yaw_inertia
    dyn = (v_x + h * dv_x, v_y + h * dv_y, r + h * dr)

    v_x_kin = v_x + h * f_x / m
    tan_steer = jnp.tan(steer)
    kin_ = (v_x_kin, v_x_kin * p.l_rear * tan_steer / L, v_x_kin * tan_steer / L)

    lam = jnp.clip((v_x - p.blend_speed_low) / (p.blend_speed_high - p.blend_speed_low), 0.0, 1.0)
    v_x, v_y, r = (lam * a + (1.0 - lam) * b for a, b in zip(dyn, kin_))
    v_x = jnp.clip(v_x, -p.max_reverse_speed, p.max_speed)

    yaw = wrap_angle(kin.yaw + h * r)
    vel_world = body_to_world(jnp.stack([v_x, v_y]), yaw)
    pos = pos + h * vel_world / p.meters_per_unit

    return pos, VehicleState(yaw=yaw, v_x=v_x, v_y=v_y, yaw_rate=r, steer=steer)


def step_vehicle(pos: chex.Array, kin: VehicleState, action: chex.Array, dt: float, p: VehicleParams):
    accel_cmd, steer_cmd = action_to_commands(action, p)
    n = p.num_substeps(dt)
    h = dt / n

    def body(_, carry):
        return _substep(*carry, accel_cmd, steer_cmd, h, p)

    return jax.lax.fori_loop(0, n, body, (pos, kin))
