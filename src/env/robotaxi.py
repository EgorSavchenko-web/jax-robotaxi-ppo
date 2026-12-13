from functools import partial
from typing import Any, Dict, Sequence, Tuple

import chex
import equinox
import jax
import numpy as np
from jax import numpy as jnp

from env import dynamics
from env.base import BaseEnv, BaseEnvParams, BaseEnvState, RADIUS
from env.dynamics import VehicleParams, VehicleState
from env.maps import TaskBank

COLLISION_DISTANCE = RADIUS
GOAL_DISTANCE = RADIUS


class RewardParams(equinox.Module):
    progress: float = 1.0
    goal: float = 10.0
    collision: float = 10.0
    time: float = 0.01
    smoothness: float = 0.02


class RobotaxiParams(BaseEnvParams):
    vehicle: VehicleParams = VehicleParams()
    reward: RewardParams = RewardParams()
    tasks: TaskBank | None = None
    spawn_pos_noise: float = 0.3
    spawn_yaw_noise: float = 0.5
    randomize_obstacles: bool = True
    cull_obstacles: bool = True


class RobotaxiState(BaseEnvState):
    map_idx: chex.Array
    vehicle: VehicleState
    prev_action: chex.Array


class RobotaxiObservation(equinox.Module):
    ray_distances: chex.Array
    ray_range_rates: chex.Array
    goal: chex.Array
    guidance: chex.Array
    ego: chex.Array
    prev_action: chex.Array
    time_left: chex.Array

    def as_vector(self) -> chex.Array:
        return jnp.concatenate(
            [
                self.ray_distances,
                self.ray_range_rates,
                self.goal,
                self.guidance,
                self.ego,
                self.prev_action,
                self.time_left,
            ],
            axis=-1,
        )

    @staticmethod
    def size(num_rays: int) -> int:
        return 2 * num_rays + 13


class RobotaxiEnv(BaseEnv):

    def init_params(
        key: chex.PRNGKey,
        map_id: int = 0,
        max_steps: int = 300,
        path_length: int = 100,
        discretization_scale: int = 1,
        perception_radius: float = 5.0,
        num_ray_sensors: int = 32,
        fov: float = jnp.pi,
        fps: float = 10,
        map_ids: Sequence[int] = (0, 1, 2),
        vehicle: VehicleParams = VehicleParams(),
        reward: RewardParams = RewardParams(),
        spawn_pos_noise: float = 0.3,
        spawn_yaw_noise: float = 0.5,
        randomize_obstacles: bool = True,
        cull_obstacles: bool = True,
    ) -> Tuple[RobotaxiParams, RobotaxiState]:
        if discretization_scale != 1:
            raise ValueError("discretization_scale != 1 is not implemented by BaseEnv")
        map_ids = tuple(map_ids)
        if map_id not in map_ids:
            map_ids = map_ids + (map_id,)

        tasks = TaskBank(
            map_ids,
            collision_distance=COLLISION_DISTANCE,
            goal_radius=GOAL_DISTANCE,
            perception_radius=perception_radius,
        )
        params = RobotaxiParams(
            max_steps_in_episode=max_steps,
            fps=fps,
            step_size=1 / fps,
            map_height_width=(tasks.height, tasks.width),
            nav_grid_shape_dtype=((tasks.height, tasks.width), jnp.float32),
            path_array_shape_dtype=((path_length, 2), jnp.float32),
            discretization_scale=discretization_scale,
            num_ray_sensors=num_ray_sensors,
            agent_FOV=fov,
            perception_radius=perception_radius,
            vehicle=vehicle,
            reward=reward,
            tasks=tasks,
            spawn_pos_noise=spawn_pos_noise,
            spawn_yaw_noise=spawn_yaw_noise,
            randomize_obstacles=randomize_obstacles,
            cull_obstacles=cull_obstacles,
        )
        tasks.path_arrays = np.stack(
            [
                np.asarray(BaseEnv._find_path(start, goal, static, params))
                for start, goal, static in zip(tasks.start_pos, tasks.goal_pos, tasks.static_obstacles)
            ]
        )
        init_state = RobotaxiEnv._initial_state(
            key, jnp.asarray(tasks.index_of(map_id)), params, randomize=False
        )
        return params, init_state

    @partial(jax.jit, static_argnames=("env_params",))
    def reset(
        key: chex.PRNGKey, env_params: RobotaxiParams, init_state: RobotaxiState | None = None
    ) -> Tuple[RobotaxiObservation, RobotaxiState]:
        if init_state is None:
            state = RobotaxiEnv.sample_initial_state(key, env_params)
        else:
            state = init_state
        return RobotaxiEnv.get_observation(state, env_params), state

    def sample_initial_state(key: chex.PRNGKey, env_params: RobotaxiParams) -> RobotaxiState:
        k_map, k_init = jax.random.split(key)
        map_idx = jax.random.randint(k_map, (), 0, env_params.tasks.num_maps)
        return RobotaxiEnv._initial_state(k_init, map_idx, env_params, randomize=True)

    def _initial_state(
        key: chex.PRNGKey, map_idx: chex.Array, env_params: RobotaxiParams, randomize: bool
    ) -> RobotaxiState:
        bank = env_params.tasks
        take = lambda arr: jnp.asarray(arr)[map_idx]
        start_pos, start_yaw = take(bank.start_pos), take(bank.start_yaw)
        static, static_mask = take(bank.static_obstacles), take(bank.static_mask)
        kin, kin_vel, kin_mask = take(bank.kinematic_obstacles), take(bank.kinematic_velocities), take(bank.kinematic_mask)

        if randomize:
            k_pos, k_yaw, k_phase = jax.random.split(key, 3)
            n_cand = 16
            offsets = jax.random.uniform(
                k_pos, (n_cand, 2), minval=-env_params.spawn_pos_noise, maxval=env_params.spawn_pos_noise
            )
            cands = start_pos + offsets
            clearance = jax.vmap(lambda p: RobotaxiEnv._min_distance(p, static, static_mask))(cands)
            ok = clearance > COLLISION_DISTANCE + 0.05
            start_pos = jnp.where(jnp.any(ok), cands[jnp.argmax(ok)], start_pos)
            start_yaw = start_yaw + jax.random.uniform(
                k_yaw, (), minval=-env_params.spawn_yaw_noise, maxval=env_params.spawn_yaw_noise
            )
            if env_params.randomize_obstacles:
                h, w = env_params.map_height_width
                t0 = jax.random.uniform(k_phase, (), minval=0.0, maxval=float(max(h, w)))
                shifted = RobotaxiEnv._advance_obstacles(kin, kin_vel, kin_mask, t0, env_params)
                safe = RobotaxiEnv._min_distance(start_pos, shifted, kin_mask) > COLLISION_DISTANCE + 0.5
                kin = jnp.where(safe, shifted, kin)

        return RobotaxiState(
            time=jnp.asarray(0, dtype=jnp.int32),
            goal_pos=take(bank.goal_pos),
            agent_pos=start_pos,
            agent_forward_dir=dynamics.heading_vector(start_yaw),
            static_obstacles=static,
            kinematic_obstacles=kin,
            kinematic_obst_velocities=kin_vel,
            path_array=take(bank.path_arrays),
            map_idx=jnp.asarray(map_idx, dtype=jnp.int32),
            vehicle=VehicleState.at_rest(start_yaw),
            prev_action=jnp.zeros(2, dtype=jnp.float32),
        )

    @partial(jax.jit, static_argnames=("env_params",))
    def step(
        key: chex.PRNGKey,
        env_state: RobotaxiState,
        action: chex.Array,
        env_params: RobotaxiParams,
    ) -> Tuple[RobotaxiObservation, RobotaxiState, chex.Array, chex.Array, Dict[str, Any]]:
        new_state, reward, done, info = RobotaxiEnv.transition(key, env_state, action, env_params)
        obs = RobotaxiEnv.get_observation(new_state, env_params)
        return obs, new_state, reward, done, info

    def transition(
        key: chex.PRNGKey, env_state: RobotaxiState, action: chex.Array, env_params: RobotaxiParams
    ) -> Tuple[RobotaxiState, chex.Array, chex.Array, Dict[str, Any]]:
        del key
        action = jnp.clip(jnp.asarray(action, dtype=jnp.float32), -1.0, 1.0)
        bank = env_params.tasks

        agent_pos, vehicle = dynamics.step_vehicle(
            env_state.agent_pos, env_state.vehicle, action, env_params.step_size, env_params.vehicle
        )
        kin_mask = jnp.asarray(bank.kinematic_mask)[env_state.map_idx]
        kinematic = RobotaxiEnv._advance_obstacles(
            env_state.kinematic_obstacles,
            env_state.kinematic_obst_velocities,
            kin_mask,
            env_params.step_size,
            env_params,
        )
        new_state = equinox.tree_at(
            lambda s: (s.time, s.agent_pos, s.agent_forward_dir, s.kinematic_obstacles, s.vehicle, s.prev_action),
            env_state,
            (
                env_state.time + 1,
                agent_pos,
                dynamics.heading_vector(vehicle.yaw),
                kinematic,
                vehicle,
                action,
            ),
        )

        static_mask = jnp.asarray(bank.static_mask)[env_state.map_idx]
        clearance = jnp.minimum(
            RobotaxiEnv._min_distance(agent_pos, new_state.static_obstacles, static_mask),
            RobotaxiEnv._min_distance(agent_pos, kinematic, kin_mask),
        )
        h, w = env_params.map_height_width
        out_of_map = jnp.any(agent_pos < -0.5) | (agent_pos[0] > w - 0.5) | (agent_pos[1] > h - 0.5)
        collision = (clearance < COLLISION_DISTANCE - 1e-4) | out_of_map
        goal = (jnp.linalg.norm(agent_pos - new_state.goal_pos) < GOAL_DISTANCE) & ~collision
        timeout = new_state.time >= env_params.max_steps_in_episode
        done = goal | collision | timeout

        rp = env_params.reward
        v_old = RobotaxiEnv._path_length_to_goal(env_state.agent_pos, env_state.map_idx, env_params)
        v_new = RobotaxiEnv._path_length_to_goal(agent_pos, env_state.map_idx, env_params)
        max_progress = (
            2.0 * env_params.vehicle.max_speed / env_params.vehicle.meters_per_unit * env_params.step_size
            + 2.0 / bank.field_scale
        )
        progress = jnp.clip(v_old - v_new, -max_progress, max_progress)
        reward = (
            rp.progress * progress
            + rp.goal * goal
            - rp.collision * collision
            - rp.time
            - rp.smoothness * jnp.sum(jnp.square(action - env_state.prev_action))
        )

        info = {
            "time": new_state.time,
            "goal": goal,
            "collision": collision,
            "timeout": timeout & ~goal & ~collision,
            "progress": progress,
            "speed": jnp.hypot(vehicle.v_x, vehicle.v_y),
            "distance_to_goal": v_new,
        }
        return new_state, reward.astype(jnp.float32), done, info

    def get_observation(env_state: RobotaxiState, env_params: RobotaxiParams) -> RobotaxiObservation:
        bank = env_params.tasks
        vp = env_params.vehicle
        veh = env_state.vehicle
        yaw = veh.yaw

        dirs = BaseEnv._generate_rays(
            forward_vec=env_state.agent_forward_dir, n_rays=env_params.num_ray_sensors, fov=env_params.agent_FOV
        )
        static, static_mask = RobotaxiEnv._relevant_static(env_state, env_params)
        t_static, _ = RobotaxiEnv._ray_cast(env_state.agent_pos, dirs, static, static_mask, COLLISION_DISTANCE)
        kin_mask = jnp.asarray(bank.kinematic_mask)[env_state.map_idx]
        t_kin, hit_kin = RobotaxiEnv._ray_cast(
            env_state.agent_pos, dirs, env_state.kinematic_obstacles, kin_mask, COLLISION_DISTANCE
        )
        dist = jnp.minimum(t_static, t_kin)
        in_range = dist < env_params.perception_radius
        dist = jnp.minimum(dist, env_params.perception_radius)

        own_vel = dynamics.body_to_world(jnp.stack([veh.v_x, veh.v_y]), yaw) / vp.meters_per_unit
        hit_vel = jnp.where((t_kin < t_static)[:, None], env_state.kinematic_obst_velocities[hit_kin], 0.0)
        rel_vel = hit_vel - own_vel
        speed_scale = vp.max_speed / vp.meters_per_unit + 1.0
        range_rate = jnp.where(in_range, jnp.sum(rel_vel * dirs, axis=-1), 0.0) / speed_scale

        to_goal = dynamics.world_to_body(env_state.goal_pos - env_state.agent_pos, yaw)
        goal_dist = jnp.linalg.norm(to_goal)
        h, w = env_params.map_height_width
        goal = jnp.stack([goal_dist / jnp.hypot(h, w), *(to_goal / (goal_dist + 1e-6))])

        row, col = bank.cell_index(env_state.agent_pos)
        guide_world = jnp.asarray(bank.guide_directions)[env_state.map_idx, row, col]
        remaining = jnp.asarray(bank.value_fields)[env_state.map_idx, row, col]
        guidance = jnp.concatenate([dynamics.world_to_body(guide_world, yaw), (remaining / (h + w))[None]])

        ego = jnp.stack(
            [veh.v_x / vp.max_speed, veh.v_y / vp.max_speed, veh.yaw_rate / 2.0, veh.steer / vp.max_steer]
        )
        time_left = 1.0 - env_state.time / env_params.max_steps_in_episode

        return RobotaxiObservation(
            ray_distances=dist / env_params.perception_radius,
            ray_range_rates=range_rate,
            goal=goal,
            guidance=guidance,
            ego=ego,
            prev_action=env_state.prev_action,
            time_left=jnp.atleast_1d(time_left).astype(jnp.float32),
        )

    def ray_vectors(env_state: RobotaxiState, obs: RobotaxiObservation, env_params: RobotaxiParams) -> chex.Array:
        dirs = BaseEnv._generate_rays(
            forward_vec=env_state.agent_forward_dir, n_rays=env_params.num_ray_sensors, fov=env_params.agent_FOV
        )
        return dirs * (obs.ray_distances * env_params.perception_radius)[:, None]

    def _relevant_static(env_state: RobotaxiState, env_params: RobotaxiParams):
        bank = env_params.tasks
        if not env_params.cull_obstacles:
            return env_state.static_obstacles, jnp.asarray(bank.static_mask)[env_state.map_idx]
        h, w = env_params.map_height_width
        col = jnp.clip(jnp.round(env_state.agent_pos[0]), 0, w - 1).astype(jnp.int32)
        row = jnp.clip(jnp.round(env_state.agent_pos[1]), 0, h - 1).astype(jnp.int32)
        idx = jnp.asarray(bank.near_static)[env_state.map_idx, row, col]
        mask = jnp.asarray(bank.near_static_mask)[env_state.map_idx, row, col]
        return env_state.static_obstacles[idx], mask

    def _path_length_to_goal(pos: chex.Array, map_idx: chex.Array, env_params: RobotaxiParams) -> chex.Array:
        bank = env_params.tasks
        row, col = bank.cell_index(pos)
        return jnp.asarray(bank.value_fields)[map_idx, row, col]

    def _min_distance(pos: chex.Array, centers: chex.Array, mask: chex.Array) -> chex.Array:
        d = jnp.linalg.norm(centers - pos, axis=-1)
        return jnp.min(jnp.where(mask, d, jnp.inf))

    def _advance_obstacles(positions, velocities, mask, dt, env_params: RobotaxiParams):
        h, w = env_params.map_height_width
        moved = jnp.mod(positions + dt * velocities, jnp.asarray([w, h], dtype=positions.dtype))
        return jnp.where(mask[:, None], moved, positions)

    def _ray_cast(origin, dirs, centers, mask, radius):
        eps = 1e-6
        m = origin[None, None, :] - centers[None, :, :]
        b = jnp.sum(m * dirs[:, None, :], axis=-1)
        c = jnp.sum(m * m, axis=-1) - radius**2
        disc = b**2 - c
        entry = -b - jnp.sqrt(jnp.maximum(disc, 0.0))
        heading_in = b < -eps
        t = jnp.where(c > eps, jnp.where((disc >= 0.0) & heading_in, entry, jnp.inf), jnp.where(heading_in, 0.0, jnp.inf))
        t = jnp.where(mask[None, :], jnp.maximum(t, 0.0), jnp.inf)
        hit = jnp.argmin(t, axis=1)
        return jnp.min(t, axis=1), hit
