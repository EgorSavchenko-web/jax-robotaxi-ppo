import os
import tempfile

import jax
import numpy as np
import pytest
from jax import numpy as jnp

from algorithms.networks import ActorCritic, gaussian_entropy, gaussian_log_prob
from algorithms.ppo import PPO, Batch, PPOConfig, Transition, load_checkpoint, save_checkpoint
from env.robotaxi import RobotaxiEnv

KEY = jax.random.PRNGKey(0)


@pytest.fixture(scope="module")
def ppo():
    params, _ = RobotaxiEnv.init_params(KEY)
    cfg = PPOConfig(num_envs=32, num_steps=16, num_minibatches=4, update_epochs=2, total_timesteps=32 * 16 * 4)
    return PPO(cfg, params)


def test_gae_matches_hand_computation():
    cfg = PPOConfig(gamma=0.9, gae_lambda=0.8)
    algo = PPO.__new__(PPO)
    algo.config = cfg
    z = jnp.zeros((3, 1))
    traj = Transition(
        obs=z, action=z, log_prob=z, value=jnp.array([[0.5], [0.4], [0.3]]),
        reward=jnp.array([[1.0], [2.0], [3.0]]), done=jnp.array([[False], [True], [False]]),
        goal=z, collision=z, episode_return=z,
    )
    adv, target = algo._gae(traj, last_value=jnp.array([1.0]))
    np.testing.assert_allclose(adv[:, 0], [2.012, 1.6, 3.6], rtol=1e-5)
    np.testing.assert_allclose(target[:, 0], [2.512, 2.0, 3.9], rtol=1e-5)


def test_gaussian_helpers():
    mean, log_std = jnp.array([0.2, -0.1]), jnp.array([-0.5, 0.3])
    action = jnp.array([0.5, 0.4])
    expected = sum(
        -0.5 * ((a - m) / np.exp(s)) ** 2 - s - 0.5 * np.log(2 * np.pi) for a, m, s in zip(action, mean, log_std)
    )
    assert float(gaussian_log_prob(action, mean, log_std)) == pytest.approx(expected, rel=1e-5)
    assert float(gaussian_entropy(log_std)) == pytest.approx(float(np.sum(log_std + 0.5 * np.log(2 * np.pi * np.e))))


def test_loss_at_collection_policy_has_no_clipping(ppo):
    runner = ppo.init(KEY)
    runner, traj = ppo._rollout(runner)
    flat = lambda x: x.reshape((-1,) + x.shape[2:])
    batch = Batch(flat(traj.obs), flat(traj.action), flat(traj.log_prob), flat(traj.value),
                  flat(traj.reward), flat(traj.reward))
    _, aux = ppo._loss(runner.params, batch)
    assert float(aux["clip_fraction"]) == 0.0
    assert abs(float(aux["approx_kl"])) < 1e-6


def test_update_runs_and_changes_params(ppo):
    runner = jax.jit(ppo.init)(KEY)
    new_runner, metrics = jax.jit(ppo.train_chunk, static_argnums=1)(runner, 2)
    for v in metrics.values():
        assert bool(jnp.all(jnp.isfinite(v)))
    before = jax.tree_util.tree_leaves(runner.params)
    after = jax.tree_util.tree_leaves(new_runner.params)
    assert any(not bool(jnp.allclose(a, b)) for a, b in zip(before, after))
    assert int(new_runner.update) == 2


def test_checkpoint_roundtrip():
    model = ActorCritic(KEY, obs_size=77, action_size=2, hidden=(16, 16))
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "model.eqx")
        save_checkpoint(path, model)
        loaded = load_checkpoint(path, obs_size=77, hidden=(16, 16))
    obs = jax.random.normal(KEY, (77,))
    np.testing.assert_allclose(model.actor(obs), loaded.actor(obs))
