from typing import Any, Dict, Optional, Tuple

import chex
import jax
from jax import numpy as jnp

from env.robotaxi import RobotaxiEnv, RobotaxiParams, RobotaxiState


class VecRobotaxi:
    def __init__(self, env_params: RobotaxiParams, num_envs: int):
        self.params = env_params
        self.num_envs = num_envs
        self.obs_size = 2 * env_params.num_ray_sensors + 13
        self.action_size = 2

    def sample_pool(self, key: chex.PRNGKey) -> RobotaxiState:
        keys = jax.random.split(key, self.num_envs)
        return jax.vmap(RobotaxiEnv.sample_initial_state, in_axes=(0, None))(keys, self.params)

    def reset(self, key: chex.PRNGKey) -> Tuple[chex.Array, RobotaxiState]:
        states = self.sample_pool(key)
        return self._observe(states), states

    def step(
        self,
        key: chex.PRNGKey,
        states: RobotaxiState,
        actions: chex.Array,
        pool: Optional[RobotaxiState] = None,
        pool_offset: chex.Array = 0,
    ) -> Tuple[chex.Array, RobotaxiState, chex.Array, chex.Array, Dict[str, Any]]:
        keys = jax.random.split(key, self.num_envs)
        new_states, rewards, dones, infos = jax.vmap(
            lambda k, s, a: RobotaxiEnv.transition(k, s, a, self.params)
        )(keys, states, actions)

        if pool is None:
            fresh = jax.vmap(RobotaxiEnv.sample_initial_state, in_axes=(0, None))(keys, self.params)
        else:
            idx = (jnp.arange(self.num_envs) + pool_offset) % self.num_envs
            fresh = jax.tree_util.tree_map(lambda x: x[idx], pool)

        select = lambda a, b: jnp.where(dones.reshape((-1,) + (1,) * (a.ndim - 1)), a, b)
        states = jax.tree_util.tree_map(select, fresh, new_states)
        return self._observe(states), states, rewards, dones, infos

    def _observe(self, states: RobotaxiState) -> chex.Array:
        return jax.vmap(lambda s: RobotaxiEnv.get_observation(s, self.params).as_vector())(states)
