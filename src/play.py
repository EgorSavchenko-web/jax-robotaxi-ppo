import argparse

import jax

from env.robotaxi import RobotaxiEnv
from utils.policies import make_policy
from utils.robotaxi_renderer import RobotaxiFrontend


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--map", type=int, default=None, help="map id (default: random map every episode)")
    parser.add_argument("--policy", default=None, help="pure_pursuit | random | ppo (default: keyboard)")
    parser.add_argument("--checkpoint", default=None, help="model file for --policy ppo")
    parser.add_argument("--no-randomize", action="store_true", help="always start at the nominal position")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    params, _ = RobotaxiEnv.init_params(jax.random.PRNGKey(args.seed), map_id=args.map or 0)
    policy = make_policy(args.policy, params, args.checkpoint) if args.policy else None
    map_idx = params.tasks.index_of(args.map) if args.map is not None else None
    RobotaxiFrontend(params, policy=policy, map_idx=map_idx, randomize=not args.no_randomize, seed=args.seed).run()


if __name__ == "__main__":
    main()
