import argparse
import csv
import dataclasses
import json
import os
import shutil
import time

import equinox as eqx
import jax
import numpy as np

from algorithms.ppo import PPO, PPOConfig, save_checkpoint
from env.robotaxi import RewardParams, RobotaxiEnv


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    defaults = PPOConfig()
    for field in dataclasses.fields(PPOConfig):
        flag = "--" + field.name.replace("_", "-")
        value = getattr(defaults, field.name)
        if isinstance(value, bool):
            parser.add_argument(flag, type=lambda s: s.lower() in ("1", "true", "yes"), default=value)
        elif isinstance(value, tuple):
            parser.add_argument(flag, type=int, nargs="+", default=list(value))
        else:
            parser.add_argument(flag, type=type(value), default=value)
    parser.add_argument("--seeds", type=int, default=1, help="independent runs trained in parallel (vmap)")
    parser.add_argument("--seed", type=int, default=0, help="first seed")
    parser.add_argument("--chunk", type=int, default=10, help="updates per compiled call (logging interval)")
    parser.add_argument("--out", default="runs/ppo")
    parser.add_argument("--checkpoint", default="checkpoints/ppo_robotaxi.eqx", help="where to copy the best model")
    parser.add_argument("--progress-weight", type=float, default=1.0, help="reward shaping weight (0 = sparse reward)")
    parser.add_argument("--resume", action="store_true", help="continue from <out>/runner.eqx if it exists")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg_kwargs = {f.name: getattr(args, f.name) for f in dataclasses.fields(PPOConfig)}
    cfg_kwargs["hidden"] = tuple(cfg_kwargs["hidden"])
    config = PPOConfig(**cfg_kwargs)
    os.makedirs(args.out, exist_ok=True)

    env_params, _ = RobotaxiEnv.init_params(
        jax.random.PRNGKey(args.seed), reward=RewardParams(progress=args.progress_weight)
    )
    ppo = PPO(config, env_params)
    seeds = list(range(args.seed, args.seed + args.seeds))
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump({**dataclasses.asdict(config), "seeds": seeds, "progress_weight": args.progress_weight}, f, indent=2)

    keys = jax.vmap(jax.random.PRNGKey)(np.array(seeds))
    runner = jax.jit(jax.vmap(ppo.init))(keys)
    chunk = jax.jit(jax.vmap(lambda r, n: ppo.train_chunk(r, n), in_axes=(0, None)), static_argnums=1)

    num_updates = config.num_updates
    print(
        f"{num_updates} updates x {config.batch_size} steps x {len(seeds)} seed(s), "
        f"obs {ppo.venv.obs_size}, hidden {config.hidden}"
    )

    runner_path = os.path.join(args.out, "runner.eqx")
    log_path = os.path.join(args.out, "log.csv")
    done_updates, elapsed = 0, 0.0
    if args.resume and os.path.exists(runner_path) and os.path.exists(log_path):
        runner = eqx.tree_deserialise_leaves(runner_path, runner)
        done_updates = int(runner.update[0])
        rows = [r for r in csv.DictReader(open(log_path)) if int(r["update"]) <= done_updates]
        if not rows:
            raise SystemExit(f"{log_path} has no rows up to update {done_updates}; delete {args.out} to restart")
        elapsed = float(rows[-1]["wall_time"])
        with open(log_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"resumed at update {done_updates}")
    log_file = open(log_path, "a" if done_updates else "w", newline="")
    writer = csv.DictWriter(log_file, fieldnames=list(rows[0])) if done_updates else None
    start = time.time() - elapsed
    while done_updates < num_updates:
        n = min(args.chunk, num_updates - done_updates)
        t0 = time.time()
        runner, metrics = chunk(runner, n)
        metrics = jax.tree_util.tree_map(np.asarray, metrics)
        dt = time.time() - t0
        done_updates += n

        for s_i, seed in enumerate(seeds):
            for u in range(n):
                row = {
                    "seed": seed,
                    "update": done_updates - n + u + 1,
                    "env_steps": (done_updates - n + u + 1) * config.batch_size,
                    "wall_time": round(time.time() - start, 2),
                }
                row.update({k: float(v[s_i, u]) for k, v in metrics.items()})
                if writer is None:
                    writer = csv.DictWriter(log_file, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
        log_file.flush()

        last = {k: v[:, -1].mean() for k, v in metrics.items()}
        sps = n * config.batch_size * len(seeds) / dt
        print(
            f"update {done_updates:4d}/{num_updates}  steps {done_updates * config.batch_size / 1e6:6.2f}M  "
            f"return {last['episode_return']:7.2f}  success {last['success_rate']:6.1%}  "
            f"crash {last['collision_rate']:6.1%}  kl {last['approx_kl']:.4f}  std {last['action_std']:.2f}  "
            f"{sps:,.0f} steps/s",
            flush=True,
        )
        for s_i, seed in enumerate(seeds):
            params = jax.tree_util.tree_map(lambda x: x[s_i], runner.params)
            save_checkpoint(os.path.join(args.out, f"seed{seed}.eqx"), ppo.model(params))
        eqx.tree_serialise_leaves(runner_path + ".tmp", runner)
        os.replace(runner_path + ".tmp", runner_path)
    log_file.close()
    total = time.time() - start
    print(f"done in {total / 60:.1f} min")

    tail = max(1, num_updates // 10)
    rows = list(csv.DictReader(open(log_path)))
    score = {
        seed: np.mean([float(r["success_rate"]) for r in rows if int(r["seed"]) == seed][-tail:]) for seed in seeds
    }
    best = max(score, key=score.get)
    os.makedirs(os.path.dirname(args.checkpoint) or ".", exist_ok=True)
    shutil.copy(os.path.join(args.out, f"seed{best}.eqx"), args.checkpoint)
    meta = {
        "seed": best,
        "hidden": list(config.hidden),
        "obs_size": ppo.venv.obs_size,
        "training_minutes": round(total / 60, 1),
        "final_success_rate": score[best],
    }
    with open(os.path.splitext(args.checkpoint)[0] + ".json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"best seed {best} (success {score[best]:.1%}) -> {args.checkpoint}")


if __name__ == "__main__":
    main()
