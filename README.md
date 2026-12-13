# JAX Robotaxi with PPO

A self-driving car in a 2D world with static and moving obstacles, written in JAX:
vehicle dynamics, perception, reward (Assignment 1) and a PPO agent trained fully on device (Assignment 2).

![PPO agent driving](media/a2_ppo.gif)

**Reports:** [Assignment 1 — Environment](reports/REPORT_A1.md) · [Assignment 2 — RL](reports/REPORT_A2.md)

| | Success rate (768 test episodes, 3 maps) |
|---|---|
| random actions | 0 % |
| scripted pure pursuit | 49.5 % |
| **PPO (this work)** | **96.4 %** (3 seeds: 96.1 ± 0.7 %) |

## Quick start

Python ≥ 3.12.

```bash
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt

pytest -q                              # unit tests
python src/play.py                     # drive yourself: W/S throttle-brake, A/D steer, R restart, Esc quit
python src/play.py --policy ppo        # watch the trained agent
python src/evaluate.py --policy ppo    # success / crash rates per map
```

All commands are run from the repository root. More commands (training, videos, plots, benchmarks) are in the "Reproducing" sections of the reports.

## Repository layout

```
src/
  env/
    base.py            provided base environment (unchanged)
    tasks.py           provided maps (unchanged)
    dynamics.py        dynamic bicycle model with tyre friction, blended with the kinematic model
    maps.py            fixed-shape map bank + precomputed navigation field
    robotaxi.py        RobotaxiEnv(BaseEnv): state, observation, reward, termination
  algorithms/
    networks.py        actor-critic MLPs (Equinox)
    ppo.py             PPO + GAE, whole training loop compiled with jax.jit
    pure_pursuit.py    scripted baseline driver
  utils/
    wrappers.py        vmap-ed batch of environments with auto-reset
    robotaxi_renderer.py  pygame renderer (extends the provided PygameFrontend)
    policies.py        policy factory (ppo / pure_pursuit / random)
  train.py  evaluate.py  play.py  record_video.py  benchmark.py  plot_*.py
tests/                 unit tests (dynamics, environment, PPO)
reports/               reports for Assignments 1 and 2
media/                 videos and figures
results/               evaluation metrics, benchmark numbers, training log
checkpoints/           trained PPO model
```

## Base environment

This repository is built on top of the course repository
[InnoRL/IAEML-assignment](https://github.com/InnoRL/IAEML-assignment): `src/env/base.py`, `src/env/tasks.py`,
`src/utils/renderer.py`, `src/utils/autoreset.py` and `src/main.py` come from there.
The original base-environment demo still works: `python src/main.py`
(on macOS: `JAX_PLATFORM_NAME=cpu python src/main.py`).
