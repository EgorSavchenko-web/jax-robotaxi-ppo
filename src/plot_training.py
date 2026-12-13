import argparse
import csv
import json
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def smooth(y, k=5):
    if len(y) < k:
        return np.asarray(y)
    kernel = np.ones(k) / k
    padded = np.concatenate([np.full(k // 2, y[0]), y, np.full(k - 1 - k // 2, y[-1])])
    return np.convolve(padded, kernel, mode="valid")


def style(ax, title, ylabel):
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    ax.set_xlabel("environment steps [M]", color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(color=GRID, linewidth=0.8)
    ax.tick_params(colors=MUTED)
    for spine in ax.spines.values():
        spine.set_visible(False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", default="runs/ppo/log.csv")
    parser.add_argument("--baseline", default="results/eval_pure_pursuit.json")
    parser.add_argument("--out", default="media/a2_training.png")
    args = parser.parse_args()

    runs = defaultdict(lambda: defaultdict(list))
    for row in csv.DictReader(open(args.log)):
        for k, v in row.items():
            runs[int(row["seed"])][k].append(float(v))
    seeds = sorted(runs)
    steps = np.array(runs[seeds[0]]["env_steps"]) / 1e6

    def stacked(key):
        n = min(len(runs[s][key]) for s in seeds)
        return np.stack([smooth(np.array(runs[s][key][:n])) for s in seeds]), steps[:n]

    baseline = json.load(open(args.baseline))["all_maps"] if os.path.exists(args.baseline) else None
    for s in seeds:
        runs[s]["timeout_rate"] = list(1.0 - np.array(runs[s]["success_rate"]) - np.array(runs[s]["collision_rate"]))

    def curve(ax, key, color, label):
        data, x = stacked(key)
        if len(seeds) > 1:
            ax.fill_between(x, data.min(0), data.max(0), color=color, alpha=0.15, linewidth=0)
        ax.plot(x, data.mean(0), color=color, linewidth=2, label=label)

    def reference(ax, key, label="pure pursuit"):
        if baseline is not None:
            ax.axhline(baseline[key], color=SERIES[1], linewidth=2, linestyle="--", label=label)

    ppo_label = f"PPO, mean of {len(seeds)} seed{'s' * (len(seeds) > 1)}"
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    ax = axes[0, 0]
    curve(ax, "success_rate", SERIES[0], ppo_label)
    reference(ax, "success_rate")
    style(ax, "Episodes that reach the goal", "share of finished episodes")

    ax = axes[0, 1]
    curve(ax, "collision_rate", SERIES[0], "PPO: crash")
    curve(ax, "timeout_rate", SERIES[2], "PPO: time-out")
    reference(ax, "collision_rate", "pure pursuit: crash")
    style(ax, "Episodes that fail: crash vs time-out", "share of finished episodes")

    for ax in (axes[0, 0], axes[0, 1]):
        ax.set_ylim(-0.02, 1.02)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))

    ax = axes[1, 0]
    curve(ax, "episode_return", SERIES[0], ppo_label)
    reference(ax, "mean_return")
    style(ax, "Episode return", "return")

    ax = axes[1, 1]
    curve(ax, "action_std", SERIES[0], ppo_label)
    style(ax, "Exploration: std of the Gaussian policy", "mean action std")

    for ax in axes.flat:
        ax.legend(frameon=False, labelcolor=INK, loc="best")
    fig.tight_layout()
    fig.savefig(args.out, dpi=110)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
