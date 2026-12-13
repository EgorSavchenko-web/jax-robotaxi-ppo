import equinox
import jax
from jax import numpy as jnp

from env import dynamics
from env.robotaxi import RobotaxiEnv, RobotaxiParams, RobotaxiState


class PurePursuitConfig(equinox.Module):
    lookahead: float = 1.5
    cruise_speed: float = 7.0
    max_lateral_accel: float = 3.0
    slow_down_distance: float = 2.5
    speed_gain: float = 0.8


def path_target(state: RobotaxiState, params: RobotaxiParams, lookahead: float) -> jnp.ndarray:
    bank = params.tasks
    width = bank.width * bank.field_scale
    successors = jnp.asarray(bank.successors)[state.map_idx].reshape(-1)
    row, col = bank.cell_index(state.agent_pos)
    n_steps = int(round(lookahead * bank.field_scale))
    flat = jax.lax.fori_loop(0, n_steps, lambda _, f: successors[f], row * width + col)
    target = bank.cell_center(flat // width, flat % width)
    near_goal = jnp.linalg.norm(state.goal_pos - state.agent_pos) < lookahead
    return jnp.where(near_goal, state.goal_pos, target)


def pure_pursuit_action(
    state: RobotaxiState, params: RobotaxiParams, cfg: PurePursuitConfig = PurePursuitConfig()
) -> jnp.ndarray:
    vp = params.vehicle
    veh = state.vehicle
    target = path_target(state, params, cfg.lookahead)

    rel = dynamics.world_to_body(target - state.agent_pos, veh.yaw) * vp.meters_per_unit
    lookahead_m = jnp.linalg.norm(rel) + 1e-6
    curvature = 2.0 * rel[1] / lookahead_m**2
    steer = jnp.arctan(vp.wheelbase * curvature)

    obs = RobotaxiEnv.get_observation(state, params)
    m = params.num_ray_sensors
    ahead = obs.ray_distances[m // 2 - 1 : m // 2 + 2] * params.perception_radius
    clearance = jnp.min(ahead)
    v_curve = jnp.sqrt(cfg.max_lateral_accel / (jnp.abs(curvature) + 1e-3))
    v_obstacle = cfg.cruise_speed * jnp.clip((clearance - 0.3) / cfg.slow_down_distance, 0.0, 1.0)
    v_target = jnp.minimum(jnp.minimum(cfg.cruise_speed, v_curve), v_obstacle)
    accel = cfg.speed_gain * (v_target - veh.v_x)

    accel_action = jnp.where(accel >= 0, accel / vp.max_accel, accel / vp.max_brake)
    return jnp.clip(jnp.array([accel_action, steer / vp.max_steer]), -1.0, 1.0)
