import dataclasses
from typing import Any, Dict, NamedTuple, Tuple

import chex
import equinox as eqx
import jax
import optax
from jax import numpy as jnp

from algorithms.networks import ActorCritic, gaussian_entropy, gaussian_log_prob
from env.robotaxi import RobotaxiParams
from utils.wrappers import VecRobotaxi


@dataclasses.dataclass(frozen=True)
class PPOConfig:
    num_envs: int = 1024
    num_steps: int = 64
    total_timesteps: int = 20_000_000
    update_epochs: int = 4
    num_minibatches: int = 8
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    lr: float = 3e-4
    anneal_lr: bool = True
    hidden: Tuple[int, ...] = (128, 128)
    init_log_std: float = -0.5

    @property
    def batch_size(self) -> int:
        return self.num_envs * self.num_steps

    @property
    def minibatch_size(self) -> int:
        return self.batch_size // self.num_minibatches

    @property
    def num_updates(self) -> int:
        return self.total_timesteps // self.batch_size


class Transition(NamedTuple):
    obs: chex.Array
    action: chex.Array
    log_prob: chex.Array
    value: chex.Array
    reward: chex.Array
    done: chex.Array
    goal: chex.Array
    collision: chex.Array
    episode_return: chex.Array


class RunnerState(NamedTuple):
    params: Any
    opt_state: Any
    env_states: Any
    obs: chex.Array
    episode_return: chex.Array
    key: chex.PRNGKey
    update: chex.Array


class Batch(NamedTuple):
    obs: chex.Array
    action: chex.Array
    log_prob: chex.Array
    value: chex.Array
    advantage: chex.Array
    target: chex.Array


class PPO:
    def __init__(self, config: PPOConfig, env_params: RobotaxiParams):
        self.config = config
        self.venv = VecRobotaxi(env_params, config.num_envs)
        template = self.make_model(jax.random.PRNGKey(0))
        _, self.static = eqx.partition(template, eqx.is_array)

        total_steps = config.num_updates * config.update_epochs * config.num_minibatches
        if config.anneal_lr:
            lr = optax.linear_schedule(config.lr, 0.0, max(total_steps, 1))
        else:
            lr = config.lr
        self.optimizer = optax.chain(optax.clip_by_global_norm(config.max_grad_norm), optax.adam(lr, eps=1e-5))

    def make_model(self, key) -> ActorCritic:
        c = self.config
        return ActorCritic(key, self.venv.obs_size, self.venv.action_size, c.hidden, c.init_log_std)

    def model(self, params) -> ActorCritic:
        return eqx.combine(params, self.static)

    def forward(self, params, obs):
        model = self.model(params)
        mean = jax.vmap(model.actor)(obs)
        value = jax.vmap(model.critic)(obs)[:, 0]
        return mean, model.log_std, value

    def init(self, key: chex.PRNGKey) -> RunnerState:
        k_model, k_env, k_run = jax.random.split(key, 3)
        params, _ = eqx.partition(self.make_model(k_model), eqx.is_array)
        obs, env_states = self.venv.reset(k_env)
        return RunnerState(
            params=params,
            opt_state=self.optimizer.init(params),
            env_states=env_states,
            obs=obs,
            episode_return=jnp.zeros(self.config.num_envs),
            key=k_run,
            update=jnp.asarray(0, dtype=jnp.int32),
        )

    def _rollout(self, runner: RunnerState) -> Tuple[RunnerState, Transition]:
        key, k_pool = jax.random.split(runner.key)
        pool = self.venv.sample_pool(k_pool)
        runner = runner._replace(key=key)

        def env_step(runner: RunnerState, t):
            key, k_act, k_env = jax.random.split(runner.key, 3)
            mean, log_std, value = self.forward(runner.params, runner.obs)
            action = mean + jnp.exp(log_std) * jax.random.normal(k_act, mean.shape)
            log_prob = gaussian_log_prob(action, mean, log_std)
            obs, env_states, reward, done, info = self.venv.step(
                k_env, runner.env_states, action, pool=pool, pool_offset=t * 7919
            )
            ep_ret = runner.episode_return + reward
            transition = Transition(
                obs=runner.obs,
                action=action,
                log_prob=log_prob,
                value=value,
                reward=reward,
                done=done,
                goal=info["goal"],
                collision=info["collision"],
                episode_return=jnp.where(done, ep_ret, 0.0),
            )
            runner = runner._replace(
                env_states=env_states, obs=obs, episode_return=jnp.where(done, 0.0, ep_ret), key=key
            )
            return runner, transition

        return jax.lax.scan(env_step, runner, jnp.arange(self.config.num_steps))

    def _gae(self, traj: Transition, last_value: chex.Array) -> Tuple[chex.Array, chex.Array]:
        c = self.config

        def step(carry, t: Transition):
            next_value, next_adv = carry
            not_done = 1.0 - t.done.astype(jnp.float32)
            delta = t.reward + c.gamma * next_value * not_done - t.value
            adv = delta + c.gamma * c.gae_lambda * not_done * next_adv
            return (t.value, adv), adv

        _, advantages = jax.lax.scan(step, (last_value, jnp.zeros_like(last_value)), traj, reverse=True)
        return advantages, advantages + traj.value

    def _loss(self, params, batch: Batch):
        c = self.config
        mean, log_std, value = self.forward(params, batch.obs)
        log_prob = gaussian_log_prob(batch.action, mean, log_std)
        log_ratio = log_prob - batch.log_prob
        ratio = jnp.exp(log_ratio)

        adv = (batch.advantage - batch.advantage.mean()) / (batch.advantage.std() + 1e-8)
        pg_loss = -jnp.mean(jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - c.clip_eps, 1 + c.clip_eps) * adv))

        value_clipped = batch.value + jnp.clip(value - batch.value, -c.clip_eps, c.clip_eps)
        v_loss = 0.5 * jnp.mean(jnp.maximum((value - batch.target) ** 2, (value_clipped - batch.target) ** 2))
        entropy = gaussian_entropy(log_std)

        loss = pg_loss + c.vf_coef * v_loss - c.ent_coef * entropy
        aux = {
            "policy_loss": pg_loss,
            "value_loss": v_loss,
            "entropy": entropy,
            "approx_kl": jnp.mean((ratio - 1.0) - log_ratio),
            "clip_fraction": jnp.mean(jnp.abs(ratio - 1.0) > c.clip_eps),
        }
        return loss, aux

    def _sgd(self, runner: RunnerState, batch: Batch):
        c = self.config
        grad_fn = jax.value_and_grad(self._loss, has_aux=True)

        def epoch(carry, key):
            params, opt_state = carry
            perm = jax.random.permutation(key, c.batch_size)
            shuffled = jax.tree_util.tree_map(lambda x: x[perm].reshape((c.num_minibatches, -1) + x.shape[1:]), batch)

            def minibatch(carry, mb: Batch):
                params, opt_state = carry
                (_, aux), grads = grad_fn(params, mb)
                updates, opt_state = self.optimizer.update(grads, opt_state, params)
                return (optax.apply_updates(params, updates), opt_state), aux

            return jax.lax.scan(minibatch, (params, opt_state), shuffled)

        key, k_epochs = jax.random.split(runner.key)
        (params, opt_state), aux = jax.lax.scan(
            epoch, (runner.params, runner.opt_state), jax.random.split(k_epochs, c.update_epochs)
        )
        runner = runner._replace(params=params, opt_state=opt_state, key=key)
        return runner, jax.tree_util.tree_map(jnp.mean, aux)

    def update(self, runner: RunnerState) -> Tuple[RunnerState, Dict[str, chex.Array]]:
        runner, traj = self._rollout(runner)
        _, _, last_value = self.forward(runner.params, runner.obs)
        advantages, targets = self._gae(traj, last_value)

        flat = lambda x: x.reshape((-1,) + x.shape[2:])
        batch = Batch(
            obs=flat(traj.obs),
            action=flat(traj.action),
            log_prob=flat(traj.log_prob),
            value=flat(traj.value),
            advantage=flat(advantages),
            target=flat(targets),
        )
        runner, losses = self._sgd(runner, batch)

        episodes = jnp.sum(traj.done)
        safe = jnp.maximum(episodes, 1)
        metrics = {
            **losses,
            "episodes": episodes,
            "episode_return": jnp.sum(traj.episode_return) / safe,
            "success_rate": jnp.sum(traj.goal) / safe,
            "collision_rate": jnp.sum(traj.collision) / safe,
            "reward_per_step": jnp.mean(traj.reward),
            "explained_variance": 1.0 - jnp.var(batch.target - batch.value) / (jnp.var(batch.target) + 1e-8),
            "action_std": jnp.mean(jnp.exp(self.model(runner.params).log_std)),
        }
        return runner._replace(update=runner.update + 1), metrics

    def train_chunk(self, runner: RunnerState, num_updates: int):
        return jax.lax.scan(lambda r, _: self.update(r), runner, None, length=num_updates)


def save_checkpoint(path: str, model: ActorCritic):
    eqx.tree_serialise_leaves(path, model)


def load_checkpoint(path: str, obs_size: int, hidden=(128, 128), action_size: int = 2) -> ActorCritic:
    template = ActorCritic(jax.random.PRNGKey(0), obs_size, action_size, hidden)
    return eqx.tree_deserialise_leaves(path, template)
