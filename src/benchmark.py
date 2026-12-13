import argparse
import json
import os
import time

import jax
from jax import numpy as jnp

from env.base import BaseEnv
from env.robotaxi import RobotaxiEnv
from utils.wrappers import VecRobotaxi


def best_time(fn, *args, repeats=3):
    out = fn(*args)
    jax.block_until_ready(out)
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        out = fn(*args)
        jax.block_until_ready(out)
        times.append(time.perf_counter() - t)
    return min(times)


def python_loop(step, state, steps, action):
    def run(state):
        key = jax.random.PRNGKey(0)
        observations = []
        for _ in range(steps):
            state, obs = step(key, state, action)
            observations.append(obs)
        return state, observations

    return run, state


def base_obs_vector(obs):
    return jnp.concatenate([jnp.atleast_1d(obs.distance_to_path), obs.direction_of_path, obs.collision_rays.ravel()])


def base_single(steps, repeats):
    params, state = BaseEnv.init_params(jax.random.PRNGKey(0), map_id=0, max_steps=10**9, path_length=100, fps=10)

    @jax.jit
    def step(k, s, a):
        obs, s, *_ = BaseEnv.step(k, s, a, params)
        return s, base_obs_vector(obs)

    run, s0 = python_loop(step, state, steps, jnp.array([0.3, 0.2]))
    return steps / best_time(run, s0, repeats=repeats)


def base_vmap_scan(num_envs, steps, repeats):
    params, state = BaseEnv.init_params(jax.random.PRNGKey(0), map_id=0, max_steps=10**9, path_length=100, fps=10)
    states = jax.tree_util.tree_map(lambda x: jnp.broadcast_to(x, (num_envs,) + x.shape), state)
    step = jax.vmap(lambda k, s, a: BaseEnv.step(k, s, a, params))

    @jax.jit
    def run(states, key):
        def body(c, k):
            obs, c, r, *_ = step(jax.random.split(k, num_envs), c, jax.random.uniform(k, (num_envs, 2), minval=-1, maxval=1))
            return c, jax.vmap(base_obs_vector)(obs).sum() + r.sum()

        return jax.lax.scan(body, states, jax.random.split(key, steps))

    return num_envs * steps / best_time(run, states, jax.random.PRNGKey(1), repeats=repeats)


def robotaxi_single(steps, repeats):
    params, state = RobotaxiEnv.init_params(jax.random.PRNGKey(0), map_id=0, max_steps=10**9)

    @jax.jit
    def step(k, s, a):
        obs, s, *_ = RobotaxiEnv.step(k, s, a, params)
        return s, obs.as_vector()

    run, s0 = python_loop(step, state, steps, jnp.array([0.3, 0.2]))
    return steps / best_time(run, s0, repeats=repeats)


def robotaxi_vmap_scan(num_envs, steps, repeats, cull, pool):
    params, _ = RobotaxiEnv.init_params(jax.random.PRNGKey(0), cull_obstacles=cull)
    venv = VecRobotaxi(params, num_envs)
    _, states = venv.reset(jax.random.PRNGKey(0))

    @jax.jit
    def run(states, key):
        k_pool, k_run = jax.random.split(key)
        reset_pool = venv.sample_pool(k_pool) if pool else None

        def body(c, inp):
            t, k = inp
            k_a, k_s = jax.random.split(k)
            actions = jax.random.uniform(k_a, (num_envs, 2), minval=-1, maxval=1)
            obs, c, r, d, _ = venv.step(k_s, c, actions, pool=reset_pool, pool_offset=t * 7919)
            return c, obs.sum() + r.sum()

        return jax.lax.scan(body, states, (jnp.arange(steps), jax.random.split(k_run, steps)))

    return num_envs * steps / best_time(run, states, jax.random.PRNGKey(1), repeats=repeats)


def recompilation_cost():
    base = []
    for map_id in range(3):
        params, state = BaseEnv.init_params(jax.random.PRNGKey(0), map_id=map_id, max_steps=1000, path_length=100)
        t = time.perf_counter()
        jax.block_until_ready(BaseEnv.step(jax.random.PRNGKey(0), state, jnp.zeros(2), params))
        base.append(time.perf_counter() - t)
    params, _ = RobotaxiEnv.init_params(jax.random.PRNGKey(0))
    step = jax.jit(lambda k, s, a: RobotaxiEnv.step(k, s, a, params))
    ours = []
    for map_idx in range(3):
        state = RobotaxiEnv._initial_state(jax.random.PRNGKey(0), jnp.asarray(map_idx), params, randomize=False)
        t = time.perf_counter()
        jax.block_until_ready(step(jax.random.PRNGKey(0), state, jnp.zeros(2)))
        ours.append(time.perf_counter() - t)
    return {"base_env_per_map_s": base, "robotaxi_per_map_s": ours, "robotaxi_compilations": step._cache_size()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-envs", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", default="results/benchmark.json")
    args = parser.parse_args()
    n, t, r = args.num_envs, args.steps, args.repeats

    cases = [
        ("BaseEnv, 1 env, Python loop", lambda: base_single(200, r)),
        (f"BaseEnv, {n // 4} envs, vmap + scan (DP under vmap)", lambda: base_vmap_scan(n // 4, t, r)),
        ("Robotaxi, 1 env, Python loop", lambda: robotaxi_single(200, r)),
        (f"Robotaxi, {n} envs, vmap + scan", lambda: robotaxi_vmap_scan(n, t, r, cull=False, pool=False)),
        (f"Robotaxi, {n} envs, + obstacle culling", lambda: robotaxi_vmap_scan(n, t, r, cull=True, pool=False)),
        (f"Robotaxi, {n} envs, + culling + reset pool", lambda: robotaxi_vmap_scan(n, t, r, cull=True, pool=True)),
    ]
    results = {"device": str(jax.devices()[0]), "cpu_cores": os.cpu_count(), "throughput": {}}
    for name, fn in cases:
        sps = fn()
        results["throughput"][name] = sps
        print(f"{name:52s} {sps:>12,.0f} env-steps/s", flush=True)
    results["recompilation"] = recompilation_cost()
    print(json.dumps(results["recompilation"], indent=2))
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
