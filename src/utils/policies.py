import json
import os
from typing import Optional

import jax
from jax import numpy as jnp

from algorithms.ppo import load_checkpoint
from algorithms.pure_pursuit import pure_pursuit_action
from env.robotaxi import RobotaxiParams


def make_policy(name: str, env_params: RobotaxiParams, checkpoint: Optional[str] = None):
    if name == "pure_pursuit":
        return jax.jit(lambda key, obs, state: pure_pursuit_action(state, env_params))
    if name == "random":
        return jax.jit(lambda key, obs, state: jax.random.uniform(key, (2,), minval=-1.0, maxval=1.0))
    if name == "ppo":
        repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        checkpoint = checkpoint or os.path.join(repo_root, "checkpoints", "ppo_robotaxi.eqx")
        meta_path = os.path.splitext(checkpoint)[0] + ".json"
        hidden = tuple(json.load(open(meta_path))["hidden"]) if os.path.exists(meta_path) else (128, 128)
        obs_size = 2 * env_params.num_ray_sensors + 13
        model = load_checkpoint(checkpoint, obs_size, hidden)
        return jax.jit(lambda key, obs, state: jnp.clip(model.actor(obs.as_vector()), -1.0, 1.0))
    raise ValueError(f"unknown policy '{name}'")
