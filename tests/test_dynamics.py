import jax
import numpy as np
import pytest
from jax import numpy as jnp

from env.dynamics import VehicleParams, VehicleState, step_vehicle

P = VehicleParams()


def simulate(action, seconds, dt=0.1, v_x=0.0, yaw=0.0, steer=0.0):
    pos = jnp.zeros(2)
    kin = VehicleState.at_rest(yaw)
    kin = VehicleState(yaw=kin.yaw, v_x=jnp.float32(v_x), v_y=kin.v_y, yaw_rate=kin.yaw_rate, steer=jnp.float32(steer))
    step = jax.jit(lambda p, k: step_vehicle(p, k, jnp.asarray(action, jnp.float32), dt, P))
    traj = []
    for _ in range(int(round(seconds / dt))):
        pos, kin = step(pos, kin)
        traj.append((np.asarray(pos), jax.tree_util.tree_map(float, kin)))
    return traj


def test_straight_acceleration_from_rest():
    traj = simulate([1.0, 0.0], seconds=1.0)
    pos, kin = traj[-1]
    assert 2.7 < kin.v_x < 3.0
    assert abs(kin.v_y) < 1e-6 and abs(kin.yaw_rate) < 1e-6
    assert pos[0] > 0.3 and abs(pos[1]) < 1e-6


def test_coasting_slows_down_and_stops():
    traj = simulate([0.0, 0.0], seconds=120.0, dt=0.5, v_x=8.0)
    speeds = np.array([k.v_x for _, k in traj])
    assert np.all(np.diff(speeds) <= 1e-6), "friction must never accelerate the car"
    assert speeds.min() >= -1e-3, "coasting must not drive backwards"
    assert speeds[-1] < 0.2


def test_braking_then_reverse_is_limited():
    traj = simulate([-1.0, 0.0], seconds=3.0, v_x=8.0)
    speeds = np.array([k.v_x for _, k in traj])
    assert speeds[4] < 8.0 - 3.0
    assert speeds.min() >= -P.max_reverse_speed - 1e-5


def test_speed_governor():
    traj = simulate([1.0, 0.0], seconds=10.0)
    assert max(k.v_x for _, k in traj) <= P.max_speed + 1e-5


def test_steering_rate_limit():
    traj = simulate([0.0, 1.0], seconds=0.1, v_x=1.0)
    assert traj[0][1].steer <= P.max_steer_rate * 0.1 + 1e-6
    traj = simulate([0.0, 1.0], seconds=1.0, v_x=1.0)
    assert traj[-1][1].steer == pytest.approx(P.max_steer, abs=1e-6)


def test_low_speed_turn_matches_kinematic_model():
    steer = 0.3
    traj = simulate([0.0, steer / P.max_steer], seconds=2.0, v_x=1.0, steer=steer)
    _, kin = traj[-1]
    expected = kin.v_x * np.tan(steer) / P.wheelbase
    assert kin.yaw_rate == pytest.approx(expected, rel=1e-3)


def test_high_speed_steady_state_understeer():
    steer, v = 0.05, 9.0
    traj = simulate([0.135, steer / P.max_steer], seconds=6.0, v_x=v, steer=steer)
    _, kin = traj[-1]
    L, m = P.wheelbase, P.mass
    K = m / L * (P.l_rear / P.cornering_stiffness_front - P.l_front / P.cornering_stiffness_rear)
    expected = kin.v_x * steer / (L + K * kin.v_x**2)
    kinematic = kin.v_x * np.tan(steer) / L
    assert K > 0, "parameters should give an understeering car"
    assert kin.yaw_rate == pytest.approx(expected, rel=0.05)
    assert kin.yaw_rate < kinematic


def test_timestep_consistency():
    a = simulate([0.7, 0.4], seconds=3.0, dt=1 / 10)[-1][0]
    b = simulate([0.7, 0.4], seconds=3.0, dt=1 / 60)[-1][0]
    assert np.linalg.norm(a - b) < 0.02


def test_no_nan_at_standstill_and_vmap():
    pos = jnp.zeros((8, 2))
    kin = jax.vmap(VehicleState.at_rest)(jnp.linspace(-3, 3, 8))
    actions = jax.random.uniform(jax.random.PRNGKey(0), (8, 2), minval=-1, maxval=1)
    f = jax.jit(jax.vmap(lambda p, k, a: step_vehicle(p, k, a, 0.1, P)))
    for _ in range(50):
        pos, kin = f(pos, kin, actions)
    leaves = jax.tree_util.tree_leaves((pos, kin))
    assert all(bool(jnp.all(jnp.isfinite(x))) for x in leaves)
