import argparse
import json

import jax
import numpy as np
from jax import numpy as jnp

from env.robotaxi import RobotaxiEnv, RobotaxiParams
from utils.policies import make_policy


def evaluate(policy, params: RobotaxiParams, map_idx: int, episodes: int, seed: int = 0):
    def episode(key):
        k_init, k_run = jax.random.split(key)
        state = RobotaxiEnv._initial_state(k_init, jnp.asarray(map_idx), params, randomize=True)
        obs = RobotaxiEnv.get_observation(state, params)

        bank = params.tasks
        kin_mask = jnp.asarray(bank.kinematic_mask)[map_idx]

        def body(carry, k):
            state, obs, done, ret, result, speed_sum = carry
            action = policy(k, obs, state)
            obs2, state2, reward, d, info = RobotaxiEnv.step(k, state, action, params)
            hit_moving = RobotaxiEnv._min_distance(state2.agent_pos, state2.kinematic_obstacles, kin_mask) < 1.0
            outcome = jnp.array(
                [
                    info["goal"],
                    info["collision"],
                    info["timeout"],
                    info["time"] * params.step_size,
                    info["collision"] & hit_moving,
                ],
                jnp.float32,
            )
            result = jnp.where(done, result, outcome)
            ret = ret + jnp.where(done, 0.0, reward)
            speed_sum = speed_sum + jnp.where(done, 0.0, info["speed"])
            return (state2, obs2, done | d, ret, result, speed_sum), None

        init = (state, obs, jnp.array(False), jnp.array(0.0), jnp.zeros(5), jnp.array(0.0))
        keys = jax.random.split(k_run, params.max_steps_in_episode)
        (_, _, _, ret, result, speed_sum), _ = jax.lax.scan(body, init, keys)
        mean_speed = speed_sum / jnp.maximum(result[3] / params.step_size, 1.0)
        return ret, jnp.concatenate([result, mean_speed[None]])

    keys = jax.random.split(jax.random.PRNGKey(seed + 1000 * map_idx), episodes)
    returns, results = jax.jit(jax.vmap(episode))(keys)
    return np.asarray(returns), np.asarray(results)


def summarize(returns, results):
    success = results[:, 0] > 0.5
    return {
        "success_rate": float(success.mean()),
        "collision_rate": float(results[:, 1].mean()),
        "collision_with_moving_rate": float(results[:, 4].mean()),
        "timeout_rate": float(results[:, 2].mean()),
        "mean_return": float(returns.mean()),
        "mean_time_to_goal_s": float(results[success, 3].mean()) if success.any() else None,
        "mean_speed_kmh": float(results[:, 5].mean() * 3.6),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", default="pure_pursuit", help="pure_pursuit | random | ppo")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--episodes", type=int, default=256, help="episodes per map")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", default=None, help="optional path to save the metrics")
    args = parser.parse_args()

    params, _ = RobotaxiEnv.init_params(jax.random.PRNGKey(0))
    policy = make_policy(args.policy, params, args.checkpoint)

    report, all_returns, all_results = {}, [], []
    for idx, map_id in enumerate(params.tasks.map_ids):
        returns, results = evaluate(policy, params, idx, args.episodes, args.seed)
        report[f"map_{map_id}"] = summarize(returns, results)
        all_returns.append(returns)
        all_results.append(results)
    report["all_maps"] = summarize(np.concatenate(all_returns), np.concatenate(all_results))

    print(f"policy: {args.policy}, {args.episodes} episodes per map")
    print(f"{'':10s} {'success':>8s} {'crash':>8s} {'(moving)':>9s} {'timeout':>8s} {'return':>8s} {'t_goal':>7s} {'km/h':>6s}")
    for name, m in report.items():
        t_goal = f"{m['mean_time_to_goal_s']:.1f}" if m["mean_time_to_goal_s"] is not None else "-"
        print(
            f"{name:10s} {m['success_rate']:8.1%} {m['collision_rate']:8.1%} {m['collision_with_moving_rate']:9.1%}"
            f" {m['timeout_rate']:8.1%} {m['mean_return']:8.2f} {t_goal:>7s} {m['mean_speed_kmh']:6.1f}"
        )
    if args.json:
        with open(args.json, "w") as f:
            json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
