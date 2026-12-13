import equinox
import jax
import numpy as np
import pytest
from jax import numpy as jnp

from env.dynamics import VehicleState
from env.maps import PAD_POSITION
from env.robotaxi import COLLISION_DISTANCE, RobotaxiEnv, RobotaxiObservation
from utils.wrappers import VecRobotaxi

KEY = jax.random.PRNGKey(0)


@pytest.fixture(scope="module")
def setup():
    return RobotaxiEnv.init_params(KEY, map_id=0, max_steps=300, fps=10)


def place(state, pos, yaw, v_x=0.0):
    veh = VehicleState.at_rest(yaw)
    veh = equinox.tree_at(lambda v: v.v_x, veh, jnp.float32(v_x))
    return equinox.tree_at(
        lambda s: (s.agent_pos, s.agent_forward_dir, s.vehicle),
        state,
        (jnp.asarray(pos, jnp.float32), jnp.array([np.cos(yaw), np.sin(yaw)], jnp.float32), veh),
    )


def test_initial_state_matches_map(setup):
    params, s0 = setup
    np.testing.assert_allclose(s0.agent_pos, [2.0, 1.0])
    np.testing.assert_allclose(s0.goal_pos, [16.0, 1.0])
    np.testing.assert_allclose(s0.agent_forward_dir, [0.0, 1.0], atol=1e-6)
    assert int(s0.time) == 0


def test_reset_returns_given_init_state(setup):
    params, s0 = setup
    _, s = RobotaxiEnv.reset(KEY, params, s0)
    assert all(bool(jnp.all(a == b)) for a, b in zip(jax.tree_util.tree_leaves(s), jax.tree_util.tree_leaves(s0)))


def test_observation_shape_range_and_rays(setup):
    params, s0 = setup
    obs, _ = RobotaxiEnv.reset(KEY, params, s0)
    vec = obs.as_vector()
    assert vec.shape == (RobotaxiObservation.size(params.num_ray_sensors),)
    assert bool(jnp.all(jnp.isfinite(vec)))
    assert bool(jnp.all((obs.ray_distances >= 0) & (obs.ray_distances <= 1)))
    m = params.num_ray_sensors
    assert float(obs.ray_distances[3 * m // 4] * params.perception_radius) == pytest.approx(1.0, abs=1e-3)
    assert float(obs.ray_distances[m // 2]) == pytest.approx(1.0)


def test_range_rate_sign(setup):
    params, s0 = setup
    s = place(s0, [2.0, 1.0], np.pi, v_x=4.0)
    obs = RobotaxiEnv.get_observation(s, params)
    m = params.num_ray_sensors
    speed = 4.0 / params.vehicle.meters_per_unit
    scale = params.vehicle.max_speed / params.vehicle.meters_per_unit + 1.0
    assert float(obs.ray_range_rates[m // 2]) == pytest.approx(-speed / scale)
    assert float(obs.ray_range_rates[0]) == pytest.approx(speed / scale)


def test_collision_is_detected_in_the_same_step(setup):
    params, s0 = setup
    s = place(s0, [2.0, 1.0], -np.pi / 2)
    _, s1, reward, done, info = RobotaxiEnv.step(KEY, s, jnp.array([1.0, 0.0]), params)
    assert bool(done) and bool(info["collision"]) and not bool(info["goal"])
    assert float(reward) < -params.reward.collision + 0.5


def test_goal_is_reached(setup):
    params, s0 = setup
    s = place(s0, [14.5, 1.0], 0.0, v_x=3.0)
    total, info = 0.0, None
    for _ in range(20):
        _, s, r, done, info = RobotaxiEnv.step(KEY, s, jnp.array([0.0, 0.0]), params)
        total += float(r)
        if bool(done):
            break
    assert bool(info["goal"]) and not bool(info["collision"])
    assert total > params.reward.goal


def test_timeout():
    params, s0 = RobotaxiEnv.init_params(KEY, map_id=0, max_steps=5)
    s, done = s0, False
    for t in range(5):
        _, s, _, done, info = RobotaxiEnv.step(KEY, s, jnp.zeros(2), params)
        assert bool(done) == (t == 4)
    assert bool(info["timeout"])


def test_progress_reward_telescopes(setup):
    params, s0 = setup
    s = s0
    v_start = float(RobotaxiEnv._path_length_to_goal(s.agent_pos, s.map_idx, params))
    total = 0.0
    for t in range(25):
        steer = 0.3 * np.sin(t / 4)
        _, s, _, done, info = RobotaxiEnv.step(KEY, s, jnp.array([0.4, steer]), params)
        assert not bool(done)
        total += float(info["progress"])
    assert total == pytest.approx(v_start - float(info["distance_to_goal"]), abs=1e-4)
    assert total > 0


def test_moving_obstacles_move_and_padding_stays_far(setup):
    params, s0 = setup
    _, s1, *_ = RobotaxiEnv.step(KEY, s0, jnp.zeros(2), params)
    mask = params.tasks.kinematic_mask[0]
    moved = s1.kinematic_obstacles - s0.kinematic_obstacles
    np.testing.assert_allclose(moved[mask], s0.kinematic_obst_velocities[mask] * params.step_size, atol=1e-5)
    assert np.all(np.asarray(s1.kinematic_obstacles)[~mask] == PAD_POSITION)


def test_spawns_are_collision_free(setup):
    params, _ = setup
    states = jax.vmap(RobotaxiEnv.sample_initial_state, in_axes=(0, None))(jax.random.split(KEY, 512), params)
    tasks = params.tasks
    for i in range(512):
        idx = int(states.map_idx[i])
        pos = np.asarray(states.agent_pos[i])
        st = tasks.static_obstacles[idx][tasks.static_mask[idx]]
        kin = np.asarray(states.kinematic_obstacles[i])[tasks.kinematic_mask[idx]]
        clearance = np.linalg.norm(np.concatenate([st, kin]) - pos, axis=1).min()
        assert clearance >= COLLISION_DISTANCE - 1e-4
    assert set(np.asarray(states.map_idx).tolist()) == {0, 1, 2}


def test_vec_env_autoreset_and_single_compilation(setup):
    params, _ = setup
    venv = VecRobotaxi(params, num_envs=64)
    step = jax.jit(venv.step)
    obs, states = jax.jit(venv.reset)(KEY)
    key = KEY
    seen_done = 0
    for _ in range(150):
        key, k_act, k_step = jax.random.split(key, 3)
        actions = jax.random.uniform(k_act, (64, 2), minval=-1, maxval=1)
        obs, states, rewards, dones, infos = step(k_step, states, actions)
        assert bool(jnp.all(jnp.isfinite(obs))) and bool(jnp.all(jnp.isfinite(rewards)))
        assert bool(jnp.all(jnp.where(dones, states.time == 0, states.time > 0)))
        seen_done += int(dones.sum())
    assert seen_done > 0
    assert obs.shape == (64, venv.obs_size)
    assert step._cache_size() == 1


def test_determinism(setup):
    params, _ = setup
    venv = VecRobotaxi(params, num_envs=8)
    run = jax.jit(lambda k: venv.step(k, venv.reset(k)[1], jnp.ones((8, 2)) * 0.5)[0])
    np.testing.assert_array_equal(run(KEY), run(KEY))


@pytest.mark.parametrize("perception_radius", [5.0, 8.0])
def test_obstacle_culling_gives_identical_observations(perception_radius):
    params_fast, _ = RobotaxiEnv.init_params(KEY, cull_obstacles=True, perception_radius=perception_radius)
    params_full, _ = RobotaxiEnv.init_params(KEY, cull_obstacles=False, perception_radius=perception_radius)
    venv = VecRobotaxi(params_fast, num_envs=256)
    _, states = venv.reset(KEY)
    step = jax.jit(venv.step)
    key = KEY
    for _ in range(30):
        key, k1, k2 = jax.random.split(key, 3)
        _, states, *_ = step(k2, states, jax.random.uniform(k1, (256, 2), minval=-0.3, maxval=1.0))
    fast = jax.vmap(lambda s: RobotaxiEnv.get_observation(s, params_fast).as_vector())(states)
    full = jax.vmap(lambda s: RobotaxiEnv.get_observation(s, params_full).as_vector())(states)
    np.testing.assert_allclose(fast, full, atol=1e-5)


def test_reset_pool_restarts_from_pool(setup):
    params, _ = setup
    venv = VecRobotaxi(params, num_envs=16)
    _, states = venv.reset(KEY)
    pool = venv.sample_pool(jax.random.PRNGKey(7))
    crash = jnp.tile(jnp.array([[1.0, 0.0]]), (16, 1))
    restarts = 0
    for t in range(40):
        _, new_states, _, dones, _ = venv.step(KEY, states, crash, pool=pool, pool_offset=t)
        idx = (np.arange(16) + t) % 16
        for i in np.flatnonzero(np.asarray(dones)):
            np.testing.assert_array_equal(new_states.agent_pos[i], pool.agent_pos[idx[i]])
            restarts += 1
        states = new_states
    assert restarts > 0
