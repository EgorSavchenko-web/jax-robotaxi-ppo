import argparse

import jax
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from jax import numpy as jnp

from env.dynamics import VehicleParams, VehicleState, step_vehicle

P = VehicleParams()
DT = 0.1
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def simulate(controller, seconds, v0=0.0):
    step = jax.jit(lambda p, k, a: step_vehicle(p, k, a, DT, P))
    pos = jnp.zeros(2)
    kin = VehicleState.at_rest(0.0)
    kin = VehicleState(yaw=kin.yaw, v_x=jnp.float32(v0), v_y=kin.v_y, yaw_rate=kin.yaw_rate, steer=kin.steer)
    xs, states = [np.zeros(2)], [kin]
    for _ in range(int(seconds / DT)):
        pos, kin = step(pos, kin, jnp.asarray(controller(kin), jnp.float32))
        xs.append(np.asarray(pos) * P.meters_per_unit)
        states.append(kin)
    return np.array(xs), states


def hold_speed(v_ref, steer_action):
    def ctrl(kin):
        a = 1.5 * (v_ref - float(kin.v_x))
        return [a / P.max_accel if a >= 0 else a / P.max_brake, steer_action]

    return ctrl


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(color=GRID, linewidth=0.8)
    ax.tick_params(colors=MUTED)
    for spine in ax.spines.values():
        spine.set_visible(False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="media/a1_dynamics.png")
    args = parser.parse_args()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    ax = axes[0]
    speeds = []
    for color, v in zip(SERIES, [2.0, 5.0, 8.0, 10.0]):
        xy, states = simulate(hold_speed(v, 1.0), seconds=8.0, v0=v)
        ax.plot(xy[:, 0], xy[:, 1], color=color, linewidth=2, label=f"{v:.0f} m/s")
        speeds.append(np.mean([np.hypot(float(s.v_x), float(s.v_y)) for s in states[-30:]]))
    ax.set_aspect("equal")
    ax.set_xlim(-9, 26)
    style(ax, "Full-lock turn: radius grows with speed", "x [m]", "y [m]")
    ax.legend(frameon=False, labelcolor=INK, title="target speed", title_fontsize=9, loc="upper right")
    print("full lock, speed reached at the end:", ", ".join(f"{s:.1f}" for s in speeds), "m/s")

    ax = axes[1]
    cases = [
        ("full throttle from rest", lambda k: [1.0, 0.0], 0.0),
        ("coasting from 10 m/s", lambda k: [0.0, 0.0], 10.0),
        ("full brake from 10 m/s", lambda k: [-1.0, 0.0], 10.0),
    ]
    for color, (label, ctrl, v0) in zip(SERIES, cases):
        _, states = simulate(ctrl, seconds=6.0, v0=v0)
        t = np.arange(len(states)) * DT
        ax.plot(t, [float(s.v_x) for s in states], color=color, linewidth=2, label=label)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    style(ax, "Longitudinal: governor, resistances, brake/reverse", "time [s]", "v_x [m/s]")
    ax.legend(frameon=False, labelcolor=INK)

    ax = axes[2]
    delta = 0.1
    speeds = np.linspace(0.5, 10.0, 20)
    sim = []
    for v in speeds:
        _, states = simulate(hold_speed(v, delta / P.max_steer), seconds=5.0, v0=v)
        sim.append(float(states[-1].yaw_rate))
    L = P.wheelbase
    K = P.mass / L * (P.l_rear / P.cornering_stiffness_front - P.l_front / P.cornering_stiffness_rear)
    ax.plot(speeds, speeds * np.tan(delta) / L, color=SERIES[0], linewidth=2, label="kinematic model")
    ax.plot(speeds, speeds * delta / (L + K * speeds**2), color=SERIES[1], linewidth=2, label="linear dynamic model")
    ax.plot(speeds, sim, color=SERIES[2], linewidth=0, marker="o", markersize=5, label="simulated (blended)")
    lo, hi = P.blend_speed_low, P.blend_speed_high
    ax.axvspan(lo, hi, color=GRID, alpha=0.6)
    ax.text((lo + hi) / 2, 0.02, "blend", ha="center", color=MUTED, fontsize=9)
    style(ax, f"Steady-state yaw rate, steering {delta} rad", "speed [m/s]", "yaw rate [rad/s]")
    ax.legend(frameon=False, labelcolor=INK)

    fig.tight_layout()
    fig.savefig(args.out, dpi=110)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
