from typing import Sequence, Tuple

import chex
import equinox as eqx
import jax
from jax import numpy as jnp


def _orthogonal_linear(key, in_size: int, out_size: int, gain: float) -> eqx.nn.Linear:
    layer = eqx.nn.Linear(in_size, out_size, key=key)
    weight = jax.nn.initializers.orthogonal(gain)(key, (out_size, in_size))
    layer = eqx.tree_at(lambda l: l.weight, layer, weight)
    return eqx.tree_at(lambda l: l.bias, layer, jnp.zeros(out_size))


class MLP(eqx.Module):
    layers: Tuple[eqx.nn.Linear, ...]

    def __init__(self, key, in_size: int, hidden: Sequence[int], out_size: int, out_gain: float):
        sizes = [in_size, *hidden, out_size]
        keys = jax.random.split(key, len(sizes) - 1)
        gains = [jnp.sqrt(2.0)] * len(hidden) + [out_gain]
        self.layers = tuple(_orthogonal_linear(k, a, b, g) for k, a, b, g in zip(keys, sizes[:-1], sizes[1:], gains))

    def __call__(self, x: chex.Array) -> chex.Array:
        for layer in self.layers[:-1]:
            x = jnp.tanh(layer(x))
        return self.layers[-1](x)


class ActorCritic(eqx.Module):
    actor: MLP
    critic: MLP
    log_std: chex.Array

    def __init__(self, key, obs_size: int, action_size: int, hidden: Sequence[int] = (128, 128), init_log_std: float = -0.5):
        k_actor, k_critic = jax.random.split(key)
        self.actor = MLP(k_actor, obs_size, hidden, action_size, out_gain=0.01)
        self.critic = MLP(k_critic, obs_size, hidden, 1, out_gain=1.0)
        self.log_std = jnp.full((action_size,), init_log_std)

    def __call__(self, obs: chex.Array):
        return self.actor(obs), self.log_std, self.critic(obs)[0]


def gaussian_log_prob(action: chex.Array, mean: chex.Array, log_std: chex.Array) -> chex.Array:
    z = (action - mean) / jnp.exp(log_std)
    return jnp.sum(-0.5 * z**2 - log_std - 0.5 * jnp.log(2.0 * jnp.pi), axis=-1)


def gaussian_entropy(log_std: chex.Array) -> chex.Array:
    return jnp.sum(log_std + 0.5 * jnp.log(2.0 * jnp.pi * jnp.e), axis=-1)
