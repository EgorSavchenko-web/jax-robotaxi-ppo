import argparse
import os

import imageio.v2 as imageio
import jax

from env.robotaxi import RobotaxiEnv
from utils.policies import make_policy
from utils.robotaxi_renderer import RobotaxiFrontend


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", default="pure_pursuit", help="pure_pursuit | random | ppo")
    parser.add_argument("--checkpoint", default=None, help="model file for --policy ppo")
    parser.add_argument("--maps", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--episodes", type=int, default=1, help="episodes per map")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-randomize", action="store_true", help="use the nominal start of each map")
    parser.add_argument("--out", default="media/video.mp4")
    parser.add_argument("--gif", default=None, help="also write a down-scaled GIF here")
    args = parser.parse_args()

    params, _ = RobotaxiEnv.init_params(jax.random.PRNGKey(args.seed), map_id=args.maps[0])
    policy = make_policy(args.policy, params, args.checkpoint)

    frames = []
    for i, map_id in enumerate(args.maps):
        front = RobotaxiFrontend(
            params,
            policy=policy,
            map_idx=params.tasks.index_of(map_id),
            randomize=not args.no_randomize,
            seed=args.seed + i,
            headless=True,
        )
        frames += front.record(episodes=args.episodes)
        print(f"map {map_id}: {front.outcome}, return {front.episode_return:+.2f}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fps = params.fps * front.interp
    imageio.mimwrite(args.out, frames, fps=fps, codec="libx264", quality=7, macro_block_size=16)
    print(f"saved {len(frames)} frames to {args.out}")
    if args.gif:
        small = [f[::2, ::2] for f in frames[::3]]
        imageio.mimwrite(args.gif, small, duration=3000 / fps, loop=0)
        print(f"saved {args.gif}")


if __name__ == "__main__":
    main()
