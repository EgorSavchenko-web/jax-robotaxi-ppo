# Assignment 1 — Robotaxi Environment

**Egor Savchenko** ([email omitted]), 

**Introduction to Adaptive and Efficient Machine Learning**

---

## 1. Summary

The created environment (with respect to task 1) is `RobotaxiEnv` in [`src/env/robotaxi.py`](../src/env/robotaxi.py). It inherits directly from `BaseEnv` and preserves the interface (`init_params`, `reset`, `step`, `get_observation`), the world (maps from `tasks.py`, circle colliders, ray-cast perception) and uses the Dinamic Programming path planner for displayed waypoints. `base.py` is not changed.

| File | Content |
|---|---|
| `src/env/dynamics.py` | vehicle model (pure JAX functions) |
| `src/env/maps.py` | fixed-shape bank of maps + precomputed navigation field |
| `src/env/robotaxi.py` | state, observation, reward, termination cond. |
| `src/utils/wrappers.py` | batch of environments with auto-reset as `vmap` |
| `src/utils/robotaxi_renderer.py` | renderer (extends the `PygameFrontend` from original repo) |
| `src/algorithms/pure_pursuit.py` | baseline driver to test the environment |
| `tests/` | 23 tests for the dynamics and the environment (+ 5 for PPO, see [`REPORT_A2.md`](./REPORT_A2.md)) |

Units: one map cell is **4 m**. Velocities and forces are in SI (international standart) units, positions in map units. The control frequency is **10 Hz** (`fps=10`), the episode limit is 300 steps (= 30 s).

I passed ЕГЭ in Physics, so, I had to remember it 😅 (and search a lot).

Important note about collision geometry: the task says, that all objects are circles with $r = 1$, while `BaseEnv._check_collisions` alerts a collision when the distance between *centres* is less than $r = 1$ - not $r = 2$ (and the provided renderer draws every object with $r = 0.5$). I preserve the `BaseEnv` logic: a point-like car centre must stay at least 1 cell away from every obstacle centre (what is the same as two circles of $r = 0.5$). I think, that with two circles of $r = 1$ maps would not be drivable: the start positions in `tasks.py` are only 1 cell away from a wall.

## 2. Vehicle dynamics

### 2.1 State and action spaces

| | Variables | Range |
|---|---|---|
| Position | $x, y$ [in cells], heading $\psi$ [in rad] | map cells, $[-\pi, \pi)$ |
| Velocity | $v_x, v_y$ [in m/s], yaw rate $r$ [in rad/s] | $v_x \in [-2, 10]$ m/s |
| Actuator | angle $\delta$ of wheels [in rad] | $[-0.5, 0.5]$ |
| **Action** (agent's output) | $a_1$: acceleration (throttle > 0, brake < 0), $a_2$: steering command | $[-1, 1]^2$ |

The action is corresponded to physical commands:

$$a_{cmd} = \begin{cases} a_1\, a_{max} & a_1 \ge 0 \\ a_1\, b_{max} & a_1 < 0 \end{cases} \qquad \delta_{cmd} = a_2\, \delta_{max}$$

Braking from staying drives the car backwards (up to 2 m/s), so the agent have ability to back out of a dead end. The steering wheel can not jump: the angle follows the command with a rate limit,
$\delta \leftarrow \delta + \mathrm{clip}(\delta_{cmd} - \delta,\ \pm\dot\delta_{max} h)$.

### 2.2 Forces

**Longitudinal.** Traction / brake force, limited by tyre friction, minus rolling resistance and aerodynamic drag:

$$F_x = \mathrm{clip}(m\, a_{cmd},\ \pm \mu m g) \;-\; c_{rr}\, m g \tanh(v_x / v_\epsilon) \;-\; c_d\, v_x |v_x|$$

($\tanh$ is a smooth $\mathrm{sign}(v)$, then, the car stops instead of oscillating around $v=0$.)

**Lateral.** Slip angles of the front and rear axle:

$$\alpha_f = \delta - \arctan\frac{v_y + l_f r}{v_x}, \qquad \alpha_r = -\arctan\frac{v_y - l_r r}{v_x}$$

A linear tyre $F_y = C_\alpha \alpha$ that saturates smoothly at the friction limit:

$$F_{y,i} = \mu F_{z,i} \tanh\!\left(\frac{C_i\, \alpha_i}{\mu F_{z,i}}\right), \qquad F_{z,f} = \frac{m g\, l_r}{L},\ F_{z,r} = \frac{m g\, l_f}{L}$$

### 2.3 Equations of motion

**Dynamic bicycle model** (inspired from Rajamani, ch. 2):

$$\dot v_x = \frac{F_x - F_{y,f}\sin\delta}{m} + v_y r, \qquad \dot v_y = \frac{F_{y,f}\cos\delta + F_{y,r}}{m} - v_x r, \qquad \dot r = \frac{l_f F_{y,f}\cos\delta - l_r F_{y,r}}{I_z}$$

**Kinematic bicycle model** (inspired by Polack et al.): $\dot v_x = F_x/m$, $\ v_y = v_x \frac{l_r}{L}\tan\delta$, $\ r = v_x \frac{\tan\delta}{L}$.

**Combination.** The slip angles are undefined at $v_x \to 0$ - dynamic model is used directly while moving above 5 m/s. Being between 3 and 5 m/s, the two models are mixed linearly (from Kabzan et al.):

$$\lambda = \mathrm{clip}\!\left(\frac{v_x - 3}{5 - 3}, 0, 1\right), \qquad (v_x, v_y, r) = \lambda\,(\cdot)^{dyn} + (1-\lambda)\,(\cdot)^{kin}$$

**Position:** $\dot\psi = r$, $\ \dot{\mathbf p} = R(\psi)\,[v_x, v_y]^\top / 4$ (m → cells). A speed governor clips $v_x$ to $[-2, 10]$ m/s (city robotaxi).

**Integration.** Semi-implicit Euler: velocities first, then the position with new velocities. One 0.1 s control step is split into sub-steps of at most 10 ms (see reflection), the action is held constant (zero-order hold).

### 2.4 Parameters

| Parameter | Value | Note |
|---|---|---|
| mass $m$, yaw inertia $I_z$ | 1200 kg, 1500 kg·m² | small car |
| $l_f$, $l_r$ (wheelbase $L$) | 1.2 m, 1.4 m (2.6 m) | |
| cornering stiffness $C_f$, $C_r$ | 80 000, 90 000 N/rad | rear stiffer causes understeer |
| friction $\mu$ | 0.9 | dry asphalt |
| rolling resistance $c_{rr}$, drag $c_d$ | 0.015, 0.4 kg/m | $c_d = \tfrac12 \rho C_d A$ |
| $a_{max}$, $b_{max}$ | 3 m/s², 7 m/s² | |
| $v_{max}$, reverse | 10 m/s (36 km/h), 2 m/s | |
| $\delta_{max}$, $\dot\delta_{max}$ | 0.5 rad, 2 rad/s | min turning radius ≈ 5 m |

### 2.5 Model choice reasons

- **Required forces.** The task requires acceleration and steering actions, also forces, as friction. The dynamic bicycle model is the simplest model where friction is able to restrict the motion: tyre forces saturate at $\mu F_z$, so the car can not turn arbitrarily sharply at speed. With the kinematic model alone any curvature will be possible at any chosen speed.
- **Speed-dependent behaviour is important for this task.** At 2 m/s the full-lock turning radius is ≈ 5 m (as in the kinematic model). At full-lock the lateral acceleration achieves ≈ 7.8 m/s² (below $\mu g = 8.8$ m/s²): when the throttle tries to reach maximum 10 m/s the car only keeps ≈ 8.7 m/s and the radius grows to ≈ 10 m (figure will be below). Therefore, speed limits how sharply the car can turn (as in reality), and the driving policy has to consider this.
- **Blending instead of switching.** Any switch will cause the state jumping. The linear blend is continuous, and below 3 m/s the suitable kinematic model is used (as described above).
- **Sub-steps.** At low speed the tyre / yaw modes are stiff: the eigenvalues are roughly $-(C_f+C_r)/(m v) \approx -47\,\mathrm{s^{-1}}$ and $-(l_f^2 C_f + l_r^2 C_r)/(I_z v) \approx -65\,\mathrm{s^{-1}}$ at $v = 3$ m/s, so explicit Euler needs $h < 2/|\lambda| \approx 30$ ms. 10 ms gives a safety reserve and makes the result almost independent of the env frame rate (I tested: 10 Hz vs 60 Hz trajectories differ by < 0.02 cells).
- **10 Hz control.** Suitable enough for driving and it keeps episodes short enough (≤ 300 decisions), which will help credit assignment in RL. The renderer interpolates three frames per step, so the videos run at 30 fps.
- **JAX-friendly.** Everything is branch-free (`jnp.where`, `clip`, `tanh`), so the step can be under `jit` and `vmap`. The sub-step loop is a `lax.fori_loop`.

### 2.6 Verification

Tests (`tests/test_dynamics.py`) check the following: acceleration from the rest, coasting which never accelerates and stops the car, braking and reverse limit, the speed governor, the steering rate limit, low-speed yaw rate equals the kinematic formula, high-speed steady-state yaw rate matches the linear bicycle model, time-step consistency and no NaN at standstill under `vmap`.

![Vehicle model](../media/a1_dynamics.png)

*Left: full-lock turns with the throttle trying to reach a target speed (the speeds actually reached are 2.0, 5.1, 7.2 and 8.7 m/s).*

*Middle: throttle from the rest (governor at 10 m/s), coasting, braking into reverse.*

*Right: steady-state yaw rate vs speed for $\delta = 0.1$ rad — the simulated model follows the kinematic at low speed and the understeering at high speed.*

## 3. Observation space

The observation is egocentric (rotated into the car frame) and normalised to approximately $[-1, 1]$. Flat vector of ($2M + 13) = 77$ values for $M = 32$ rays:

| Part | Size | Content |
|---|---|---|
| ray distances | $M$ | free distance along every ray / perception radius (5 cells), 360° |
| ray range rates | $M$ | relative velocity of the touched obstacle along the ray (negative = closing in), 0 if nothing |
| goal | 3 | distance to the goal, cos and sin of bearing |
| guidance | 3 | direction of the planned path and remaining path cost |
| ego state | 4 | $v_x$, $v_y$, $r$, $\delta$ |
| previous action | 2 | |
| time left | 1 | $1 - t / T$ |

Design decisions:

- **Rays measure free travel distance.** Rays start at the car centre and touch circles with the *collision* radius, so the value is exactly equal to how far the car can move in that direction before being in crash. I also fixed an edge case: when the car touches an obstacle (the start positions in `tasks.py` can be exactly at the collision distance from walls), a ray tangent to that obstacle returned 0 because of floating-point error.
- **Range-rate.** A single snapshot of distances can not tell, whether an obstacle comes or moves away. Adding the radial relative velocity per ray overcomes this difficulty; real radars measure this quantity.
- **Guidance from the planner.** The goal can often be behind a wall, so the bearing to the goal alone is misleading. The planned path direction tells where to go to bypass obstacles (see §4.1 for the planner).
- **Ego state and previous action** are needed because of the dynamics: the same steering command can have different effect at different speeds. The steering angle lags the command.
- **Time left** makes the time limit to be a part of the state, so the time-outs are proper terminal states (by Pardo et al.).

## 4. Reward function

### 4.1 Navigation field

The obstacles with mark `#` can not move, so I solve the static navigation problem just once per map, when the environment is created. A value-iteration (DP) field $D(\mathbf p)$, the cost of the cheapest 8-connected path to the goal, is computed on a grid 4× more detailed than the map (run on device with `lax.while_loop` until converge). Travelling costs path length + extra cost near obstacles, so the planned route keeps a safety reserve when it is possible. Moving obstacles are not in the field — the agent have to handle them using perception.

### 4.2 Reward

$$r_t = w_p \big(D(\mathbf p_t) - D(\mathbf p_{t+1})\big) + w_g\,\mathbb 1[\text{goal}] - w_c\,\mathbb 1[\text{crash}] - w_t - w_s \lVert a_t - a_{t-1} \rVert^2$$

| Term | Weight | Purpose |
|---|---|---|
| progress along the planned way | $w_p = 1$ per unit of path cost (≈ cell) | dense learning signal |
| goal reached (terminal) | $w_g = 10$ | the task |
| collision or leaving the map | $w_c = 10$ | safety |
| time | $w_t = 0.01$ per step | prefer faster routes, do not stand |
| action smoothness | $w_s = 0.02$ | passenger comfort |

Termination: goal (distance < 1), collision (distance to any obstacle < 1, or out of the map), time-out (300 steps).

### 4.3 Why this reward

- **Sparse reward is not enough.** A random policy crashes in 100% of episodes and never reaches the goal (table in §6) - goal-only reward gives almost no signal.
- **Potential-based shaping.** The progress term is a difference of a potentials, $\Phi(s') - \Phi(s)$ with $\Phi = -D$ (Ng et al.). Over an episode it telescopes to $D(\text{start}) - D(\text{end})$, so it can not be farmed by driving in circles. Strictly, Ng et al. introduces the discounted form $\gamma\Phi(s') - \Phi(s)$, what provably preserves the optimal policy. I use the undiscounted difference (see reflection) because then the sum over an episode is exactly the progress made. The difference between the two forms is $(1-\gamma)D(s')$ per step, with $\gamma = 0.99$ a small extra per-step cost proportional to the remaining distance and that push in the same direction as the time penalty.
- **Path distance, not Euclidean distance.** On maps 0 / 1 the goal is to the right of the start, behind a wall. Euclidean progress will push driving into the wall (a local optimum). The DP field rewards progress along the real route.
- **Magnitudes.** The total progress from the start is about 21–22 per episode (the path cost $D$ at the start), a usual step gives 0.1–0.3. The crash penalty (10) is large enough that crashing near the goal is worse than arriving, but not so large that the agent learns to stand (standing costs $0.01 \cdot 300 = 3$ and gives no progress).
- **Safety clip.** The progress term is clipped to the largest change possible in 1 step (+ field discretisation) - a numerical artefact of the field can not produce a huge reward.

## 5. Changes with respect to `BaseEnv`

While testing the base environment (provided) I probably found several issues. They have been fixed in the subclass, `base.py` remains unchanged:

1. `BaseEnvObservation.as_vector()` crashes (it concatenates a 0-d scalar with a $(M, 2)$ array). Fixed `RobotaxiObservation.as_vector()` returns a flat vector.
2. Termination and reward were computed on the state *before* move - a one-step problem. Now they are evaluated on the new state.
3. The path replanning condition `jnp.mod(new_time, fps)` is inverted: DP runs on 59 of 60 steps instead of once per each second. Moreover, under `vmap` a `lax.cond` with a batched predicate evaluates both branches (see reflection again), so DP would run on every step for each environment. The static part of navigation is currently precomputed once per map (§4.1).
4. Maps have different numbers of obstacles, so a new map means new array shapes - in JAX this is recompilation (see reflection). As a solution all maps are padded to the same shapes with masked "far away" obstacles and stored in a constant `TaskBank`; one compiled `step` serves all maps.
5. `AutoResetWrapper` has a `jax.debug.print` inside the jitted reset; `VecRobotaxi` uses an element-wise select and computes the observation once only per step.

## 6. Results

**Video:** [`media/a1_pure_pursuit.mp4`](../media/a1_pure_pursuit.mp4) — the pure-pursuit driver (as Coulter) follows the planned path on maps 0, 1, 2. It slows down for curves and for obstacles straight ahead, but ignores moving obstacles: on maps 0 and 1 it was hit by a moving obstacle, on map 2 it reaches the goal. This shows why a learning agent is needed.

Baselines = 256 episodes per map with random start position, heading and obstacle phase (`python src/evaluate.py`):

| Policy | Map 0 | Map 1 | Map 2 | All maps | Mean return |
|---|---|---|---|---|---|
| random actions | 0 % | 0 % | 0 % | 0 % | −11.4 |
| pure pursuit | 64.5 % | 58.6 % | 25.4 % | 49.5 % | 13.3 |

*(all failures are collisions with moving obstacles, no time-outs)*

## 7. Difficulties and how I resolved them (reflection)

During work I faced some issues, which had to be corrected.

1. First of all, as I described above, in the task all objects are denoted as circles with $r = 1$, while `BaseEnv` counts as collision, when distance between centers $< 1$ (not 2). I revealed it when checking `base.py` and left the rule from `BaseEnv`.

2. `lax.cond` under `vmap` becomes from scalar to something like boolean array. I did not expect by logic, that being under `vmap` `lax.cond` will execute both branches, not one. It was revealed by analysing `step()`. Eventually, I found, that JAX documentation states explicitly: `lax.cond` under `vmap` becomes `select`.

3. Control frequency and integration frequency are not the same. Explicit Euler became unstable with step 0.1 s. It was revealed by analysis of eigenvalues. As a solution I decided to use sub-steps ≤ 10 ms and semi-implicit Euler.

4. Maps have different number of obstacles, what causes different array sizes. In JAX array shape is a part of compilation key, then, it requires recompilation. Padding to common shapes is used as a solution.

5. Classical potential-based shaping (from Ng et al.) made receiving reward possible for staying without movements (formally it does not change the optimal policy, see §4.3). That is why I use version without $\gamma$: $\Phi(s') - \Phi(s)$, its sum over an episode is exactly the progress made.

6. I've ran a pure-pursuit: the car remained at the same point (2.87, 3.42) in front of a wall for the entire 300-step duration. I discovered, that the shortest path tends to hug the walls closely. To overcome this, I added a penalty for proximity to obstacles within the navigation field.

7. The starting point in `tasks.py` is positioned exactly at the distance of a collision with a wall; a ray yielded zero due to a floating-point error. I’ve separated the "outside" and "on-the-boundary" cases, taking the ray's direction into account (edge case).

8. Pure-pursuit ignores moving obstacles: 49.5 % of success – and all failures resulting from collisions with moving obstacles. This is a motivation to using RL algorithm.

## 8. Reproducing the results

Python ≥ 3.12 (required by JAX 0.11).

```bash
python -m venv .venv
source .venv/bin/activate            # For Windows: .venv\Scripts\activate
pip install -r requirements.txt

pytest -q                                                        # all tests
python src/play.py --map 0                                       # drive yourself: W/S, A/D, R - restart
python src/play.py --policy pure_pursuit                         # see baseline
python src/record_video.py --policy pure_pursuit --maps 0 1 2 --no-randomize --out media/a1_pure_pursuit.mp4
python src/plot_dynamics.py --out media/a1_dynamics.png
python src/evaluate.py --policy pure_pursuit --episodes 256
```


## References

1. R. Rajamani. *Vehicle Dynamics and Control*, 2nd ed. Springer, 2012.
2. P. Polack, F. Altché, B. d'Andréa-Novel, A. de La Fortelle. The kinematic bicycle model: a consistent model for planning feasible trajectories for autonomous vehicles? *IEEE Intelligent Vehicles Symposium*, 2017.
3. J. Kabzan et al. AMZ Driverless: the full autonomous racing system. *Journal of Field Robotics*, 2020.
4. A. Y. Ng, D. Harada, S. Russell. Policy invariance under reward transformations: theory and application to reward shaping. *ICML*, 1999.
5. F. Pardo, A. Tavakoli, V. Levdik, P. Kormushev. Time limits in reinforcement learning. *ICML*, 2018.
6. R. C. Coulter. Implementation of the pure pursuit path tracking algorithm. CMU-RI-TR-92-01, 1992.
