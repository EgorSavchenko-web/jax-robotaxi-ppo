# Assignment 2 — Learning to Drive the Robotaxi with PPO

**Egor Savchenko** ([email omitted]), 

**Introduction to Adaptive and Efficient Machine Learning**

---

## 1. Experimental set up

### 1.1 Task

The agent must control the robotaxi from Assignment 1 ([REPORT_A1](REPORT_A1.md)) and has to reach the goal on any map (out of 3) without hitting walls or moving obstacles. One policy should be trained for all maps:

- every episode starts on a **random map**;
- the start position is varies by up to ±0.3 cells, the heading by up to ±0.5 rad;
- the moving obstacles start at a **random phase** of their motion.

Agent can not memorise a single trajectory - it has to percept and react.

| MDP element | Value |
|---|---|
| Observation | 77 values: 32 ray distances + 32 range-rates, goal (3), planner guidance (3), $v_x, v_y, r, \delta$, previous action (2), time left (described in [REPORT_A1](REPORT_A1.md)) |
| Action | continuous, $[-1, 1]^2$: acceleration and steering command |
| Reward | progress along the planned path + 10(goal) − 10(crash) − 0.01(step) − 0.02 $\lVert \Delta a \rVert^2$ |
| Terminate | goal, collision or leaving the map, 300 steps (30 s) |
| Control rate | 10 Hz, physics sub-step = 100 Hz |
| Discount | $\gamma = 0.99$ (horizon ≈ 100 steps = 10 s) |

### 1.2 Protocol

- **Training:** 3 independent seeds × 20 000 000 environment steps, all three trained in parallel in one program (§3).
- **Evaluation:** the policy mean (no sampling noise), 256 episodes per map with random starts, random seeds (different from training - `src/evaluate.py`). Metrics: success, crash, time-out rates, return, time to reach the goal.
- **Baselines:** uniformly random actions, the scripted pure-pursuit driver from A1 (follows the planned path, slows down for curves and obstacles ahead, but does not reason about moving obstacles).
- **Hardware:** a VM with **2 CPU cores, no GPU** (Google Colab). That is why the computational side (§3) mattered a lot.

## 2. RL model: PPO

### 2.1 PPO is the choice

- The action space is continuous, so value-based methods (DQN) can not be applied directly; a policy-gradient method with a Gaussian policy is the natural choice.
- PPO is on-policy. On-policy methods need a lot of real samples, but here samples are very cheap: thousands of environments can run in parallel on the same device, so a large batch of fresh data is collected on every iteration.
- PPO limits how far each update can move the policy (clipped objective), which makes training stable. It is the algorithm recommended for the assignment.

### 2.2 Policy and value networks

`src/algorithms/networks.py`:

- **Actor:** MLP 77 → 128 → 128 → 2 with `tanh`. Output: mean $\mu_\theta(s)$ of a diagonal Gaussian. The log standard deviation is a separate learned vector (state-independent), initialised to −0.5 (std ≈ 0.6).
- **Critic:** a separate MLP 77 → 128 → 128 → 1 estimating $V_\phi(s)$. Separate networks avoid the value loss interference with the policy features.
- Orthogonal initialisation: gain $\sqrt 2$ for hidden layers, 0.01 for the policy head, 1 for the value head.
- The sampled action is clipped to $[-1, 1]$ by the environment; the log-probability is computed for the unclipped sample, so the probability ratio stays correct.

### 2.3 Algorithm

`src/algorithms/ppo.py`. One iteration:

1. **Roll out.** $N = 1024$ environments × $T = 64$ steps = 65 536 transitions with the actual policy $\pi_{\theta_{old}}$.
2. **Advantages (GAE).** With $\delta_t = r_t + \gamma (1 - d_t) V(s_{t+1}) - V(s_t)$:

   $$\hat A_t = \delta_t + \gamma\lambda (1 - d_t) \hat A_{t+1}, \qquad \hat R_t = \hat A_t + V(s_t)$$

   $\lambda = 0.95$ trades bias (small $\lambda$, trusts the critic) against variance (large $\lambda$, trusts the sampled returns). So-called MC–TD trade-off. $d_t = 1$ cuts the bootstrap at episode end. Time-outs are also treated as termination of the episode: the remaining time is part of the observation, then, the time limit is part of the MDP (inspired by Pardo et al.).
3. **Optimisation.** 4 epochs over the batch, 8 shuffled minibatches of 8192, Adam optimizer. The loss per minibatch:

   $$r_t(\theta) = \frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{old}}(a_t|s_t)}, \qquad L^{CLIP} = -\mathbb E\left[\min\big(r_t \hat A_t,\ \mathrm{clip}(r_t, 1-\epsilon, 1+\epsilon)\hat A_t\big)\right]$$

   $$L = L^{CLIP} + c_v \cdot \tfrac12 \mathbb E\left[\max\big((V_\phi - \hat R)^2, (V^{clip}_\phi - \hat R)^2\big)\right] - c_e\, \mathcal H[\pi_\theta]$$

   The clip removes the incentive to move the ratio outside $[1-\epsilon, 1+\epsilon]$, such that one batch can not change the policy too much (clipped objective). Advantages are normalised per each minibatch. The value prediction is clipped around the old value by the same way.

| Hyper-parameter | Value |
|---|---|
| parallel environments × rollout length | 1024 × 64 (batch 65 536) |
| total environment steps | 20 000 000 (305 iterations) |
| epochs × minibatches | 4 × 8 |
| $\gamma$, $\lambda$ (GAE) | 0.99, 0.95 |
| clip $\epsilon$ | 0.2 |
| value coefficient $c_v$, entropy coefficient $c_e$ | 0.5, 0 |
| learning rate | decaying, $3\cdot10^{-4}$, linearly annealed to 0 |
| Adam $\epsilon$, gradient clipping | $10^{-5}$, global norm 0.5 |
| hidden layers | 128, 128 (`tanh`) |

**Exploration** as a part of exploration-exploitation trade-off comes from the Gaussian noise. The entropy coefficient is 0 (Huang et al.): exploration is controlled by the learned std, which starts at 0.6 and decreases to about 0.3, when the policy becomes more certain (figure in §4.1). The std never collapsed, so no entropy bonus is needed.

The implementation is tested in `tests/test_ppo.py`: GAE against a hand-computed example (including an episode boundary), the Gaussian log-probability and entropy, zero clipping, zero KL when evaluated on the collection policy, full update, and checkpoint save / load.

## 3. Computational optimisations

The whole RL loop runs on the device as compiled XLA code. Python is only used between chunks of iterations to write logs and checkpoints.

### 3.1 What was done

1. **Everything is written as pure JAX function.** The environment step, the rollout, GAE and the SGD epochs are compiled together with `jax.jit`. Loops are `lax.scan` (rollout over time, GAE backwards through time, epochs, minibatches) or `lax.fori_loop` (physics sub-steps), so there is no Python overhead per step. Ten PPO iterations are fused into one compiled call (`train_chunk`).
2. **Vectorisation with `vmap`.** 1024 environments are stepped as one computation (batched). The network forward pass is batched in the same way.
3. **Independent seeds with `vmap`.** The three training seeds are the same program with an extra batch axis. 3 seeds × 20 M steps took 20.7 min (≈ 48 000 steps/s), one seed × 20 M steps took 15.8 min (≈ 21 000 steps/s): three times more data for 30 % more time. That is because larger batched operations increase CPU utilisation.
4. **No `lax.cond` with expensive branches inside the step.** Under `vmap`, a `cond` with a batched predicate turns into a `select` and evaluates both branches (as it was discussed in the reflection of A1, §7). In original `BaseEnv` this makes the DP path planner run on every step for every environment. In the robotaxi new static navigation problem is solved once per map (when the environment is created - A1 §4.1).
5. **Fixed shapes mean one compilation.** All maps are padded to the same number of obstacles (with masks), so changing the map can not trigger recompilation (discussed in the reflection of A1, §7 as well).
6. **Cheaper perception.** Profiling showed that the observation dominated the step. Two changes: for static obstacles (never move) hit index is not needed and only the 7 moving obstacles go through `argmin`; every map cell has a precomputed list of static obstacles, a ray can reach from that cell (≤ 51 instead of 87). Observation time for 1024 envs: from 30.2 ms to 8.7 ms.
7. **Reset pool.** Auto-reset with a `select` means the reset state is computed for *every* environment on *every* step. Sampling a start state is relatively expensive: 18 ms per step for 1024 envs. Now a pool of start states is sampled once per rollout and finished environments take the next pool entry. The observation is computed only once per step, for the state which is kept.

### 3.2 Measurements

`python src/benchmark.py` (env steps per second; compilation excluded; best of 3). Every compiled function returns the observation, XLA removes the non-used perception code otherwise and result looks better than it is (my first benchmark made exactly this mistake - see reflection):

| Configuration | env-steps / s | vs. first row |
|---|---:|---:|
| `BaseEnv`, 1 env, Python loop | 2 976 | 1× |
| `BaseEnv`, 256 envs, `vmap` + `scan` | 5 333 | 1.8× |
| Robotaxi, 1 env, Python loop | 9 025 | 3.0× |
| Robotaxi, 1024 envs, `vmap` + `scan` | 71 907 | 24× |
| + obstacle lists per cell | 89 888 | 30× |
| + reset pool | **193 376** | **65×** |

*Absolute numbers on a VM can change, but the ratios are stable. The split of static / moving ray casts (§3.1, item 6) is already included in all robotaxi rows.*

Note, that the robotaxi step does much more work, than the base step, however, it is still faster, because it contains no path planning.

Changing the map: `BaseEnv.step` recompiles for every map (0.69 s, 0.74 s, 0.67 s), the robotaxi step compiles only once (0.67 s), then runs on the other maps in ~ 1 ms (`_cache_size() == 1`).

End-to-end training throughput (environment + network + SGD, measured during the training runs) went from ~ 7 200 steps/s in the first version to ~ 21 000 steps/s (one seed) and ~ 48 000 steps/s (three seeds). The full experiment — 3 seeds × 20 000 000 steps — takes **~ 20.7 min on 2 CPU cores**.

## 4. Results

### 4.1 Learning curves

![Training](../media/a2_training.png)

*Mean over 3 seeds (band: min–max), smoothed over 5 iterations. Rates are computed over episodes, which ended in each iteration, with the stochastic training policy. Dashed: the pure-pursuit baseline.*

The curves show three phases, the same in all 3 seeds:

1. **0–1 M steps: learning not to crash.** At first almost every episode ends in a crash (random steering at the start). The quickest way to avoid the −10 penalty is to drive slowly or stop, so the amount of time-outs jumps to over 80 %.
2. **1–4 M steps: learning to drive to the goal.** The progress reward pulls the agent forward again. Crashes temporarily rise (to ~ 38 %) because the agent is faster and moves further, but the success rate grows from 0 to ~ 80 %. Surpasses pure-pursuit at ~ 2 M steps.
3. **4–20 M steps: refinement.** Crashes slowly drop from ~ 15 % to ~ 6 %, mostly by learning to deal with the moving obstacles. Time-outs disappear completely (~ 0 %). The policy std drops from 0.6 to 0.3: as the policy becomes more stable, exploration decreases.

The seeds are very close to each other (narrow band), so the result is not a lucky seed.

### 4.2 Evaluation

Deterministic policy (mean action), 256 episodes per map (`python src/evaluate.py --policy ppo`):

| Policy | Map 0 | Map 1 | Map 2 | **All maps** | Crash | Time to goal | Return |
|---|---:|---:|---:|---:|---:|---:|---:|
| random actions | 0 % | 0 % | 0 % | **0 %** | 100 % | — | −11.4 |
| pure pursuit (scripted) | 64.5 % | 58.6 % | 25.4 % | **49.5 %** | 50.5 % | 15.9 s | 13.3 |
| PPO, submitted checkpoint (seed 0) | 96.9 % | 99.2 % | 93.0 % | **96.4 %** | 3.6 % | 12.4 s | 28.2 |
| PPO, 3 seeds (mean ± std) | 97.8 ± 0.8 % | 98.7 ± 0.5 % | 91.8 ± 2.0 % | **96.1 ± 0.7 %** | 3.9 % | 12.3 s | 28.0 |

(No PPO episode ended with a time-out. Files: `results/eval_*.json`.)

- **PPO drives faster and safer simultaneously.** Its mean speed is 24 km/h vs 15 km/h for pure-pursuit, it reaches 36 km/h speed limit on open stretches and its successful runs take 12.3 s instead of 15.9 s (−23 %). Pure-pursuit uses a fixed cautious speed profile, while PPO learned how much speed the dynamics and the obstacles allow.
- **Moving obstacles are the only difficulty.** All crashes of pure-pursuit (50.5 % of episodes) and all crashes of PPO (3.6 %) are collisions with moving obstacles (`collision_with_moving_rate` in `results/eval_*.json`). Pure-pursuit only reacts to what is straight ahead, PPO gets the rays with range-rates and learned to bypass far more reliably.
- **Map 2 is the hardest** (= 91.8 %). Its crashes happen at the vertical lane of moving obstacles at x = 12, which the route crosses soon after the start, and at the actual start: horizontal obstacles wrap around the map (through the walls) and run along the start row. On maps 0 / 1 the remaining crashes are likewise with the vertical column and with the horizontal obstacles crossing the start corridor.
- The checkpoint was chosen by the training success rate. In the evaluation, seed 1 is slightly better than the checkpoint (96.6 % against 96.4 %). The difference is within the spread between seeds.

### 4.3 Ablation: is reward shaping needed?

Same set up, but the progress term is switched off (`--progress-weight 0`). Remains only goal, crash, time and smoothness terms. 1 seed, 10 000 000 steps. The budget is half of the main run, but the main run already reached ~ 80 % success after 4 M steps, so 10 M is enough to see the difference:

| Reward | Success | Crash | Time-out | Mean speed |
|---|---:|---:|---:|---:|
| with progress shaping (main run, 20 M steps) | 96.4 % | 3.6 % | 0 % | 24 km/h |
| **without** progress shaping (10 M steps) | **0 %** | 3.3 % | **96.7 %** | 6.5 km/h |

(`results/eval_sparse_reward.json`, `results/train_log_sparse.csv`; same evaluation as above. In the training log the success rate is 0 in each iteration.)

Without shaping the agent never reached the goal during the whole run, so the goal bonus was never observed and could not be learned. It learns to avoid the −10 crash penalty: creep around at walking speed until the time limit (time-out costs only 3). This is exactly the local optimum from the first training phase of the main run (§4.1), but here nothing pulls the agent out of it. This confirms the reasoning in A1 §4.3 that a sparse reward is too hard to explore in this environment.

### 4.4 Video

[`media/a2_ppo.mp4`](../media/a2_ppo.mp4) — the trained policy, two episodes on each map with random starts.

![PPO driving](../media/a2_ppo.gif)

The blue line is the planned path of the static navigation field (ignores moving obstacles). The agent does not follow it precisely: it accelerates to the speed limit on the open parts and takes its own, smoother line through the corners.

### 4.5 Checkpoint

`checkpoints/ppo_robotaxi.eqx` (Equinox serialisation of the actor-critic, 0.2 MB) + `checkpoints/ppo_robotaxi.json` (architecture, seed). It is the seed with the best success rate over the last 10 % of training.

## 5. Difficulties and how I resolved them (reflection)

The following most important difficulties were resolved:

1. First benchmark showed 60 000 env-steps/s, while for real training it was 20 000 env-steps/s. The reason was hidden in "dead code elimination": step result (observation) was not computed at all. As a solution I forced benchmark to consume all outputs.

2. First PPO implementation yielded 7 200 steps/s. Profiling revealed 30 ms for observation and 18 ms for reset per each step. Optimizations were: restricting rays to nearby obstacles, using separate casting passes for static and dinamic objects, implementing a reset pool. This increased performance to 21 000 steps/s (1 seed) and 48 000 steps/s (3 seeds). Optimization of `get_observation` (instead of checking all obstacles for each ray): a) Static objects can be processed easier. b) `argmin` only for moving objects. c) For each cell store a precomputed list of reachable obstacles and do not check others.

4. As I described above, after ~ 1 000 000 steps 80% of episodes terminated by a time-out: the agent learned to stand to avoid receiving a penalty of −10. Ablation without shaping: 0% success, 97% timeouts. Shaping is what actually makes it possible to reach the goal.

5. One seed ≈ 21 000 steps/s; 3 seeds through `vmap` ≈ 48 000 steps/s (§3.1). Better CPU utilization for batch operations.

6. RL closed the motivation by surpassing pure-pursuit with ≈ 2× success rate (96.4 % vs 49.5 %) and −23 % time.

## 6. Reproducing the results

Python ≥ 3.12. CPU can be enough; on Linux/WSL with an NVIDIA GPU `pip install -U "jax[cuda12]"` can be used.

```bash
pip install -r requirements.txt
pytest -q                                                   # all tests

# use the provided checkpoint
python src/play.py --policy ppo                             # watch the agent
python src/evaluate.py --policy ppo --json results/eval_ppo.json
python src/record_video.py --policy ppo --maps 0 1 2 --episodes 2 --seed 3 --out media/a2_ppo.mp4
python src/record_video.py --policy ppo --maps 2 --seed 3 --out runs/readme.mp4 --gif media/a2_ppo.gif   # GIF from README

# train from scratch: 3 seeds x 20 M steps, writes runs/ppo_final and overwrites checkpoints/ppo_robotaxi.eqx
python src/train.py --seeds 3 --out runs/ppo_final
python src/evaluate.py --policy ppo --checkpoint runs/ppo_final/seed1.eqx --json results/eval_ppo_seed1.json   # same for seed2
python src/plot_training.py --log runs/ppo_final/log.csv --out media/a2_training.png

# ablation without reward shaping. And benchmarks
python src/train.py --progress-weight 0 --total-timesteps 10000000 --out runs/sparse --checkpoint runs/sparse/best.eqx
python src/evaluate.py --policy ppo --checkpoint runs/sparse/best.eqx --json results/eval_sparse_reward.json
python src/benchmark.py --out results/benchmark.json
```

The training log of the reported run is kept in `results/train_log.csv`, so the figure can be re-plotted without training: `python src/plot_training.py --log results/train_log.csv`.

## References

1. J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov. Proximal Policy Optimization Algorithms. arXiv:1707.06347, 2017.
2. J. Schulman, P. Moritz, S. Levine, M. Jordan, P. Abbeel. High-Dimensional Continuous Control Using Generalized Advantage Estimation. ICLR, 2016.
3. S. Huang, R. F. J. Dossa, A. Raffin, A. Kanervisto, W. Wang. The 37 Implementation Details of Proximal Policy Optimization. ICLR Blog Track, 2022.
4. C. Lu et al. PureJaxRL — end-to-end RL training in JAX: https://github.com/luchris429/purejaxrl (idea of compiling the whole training loop; the code here is my own).
5. F. Pardo, A. Tavakoli, V. Levdik, P. Kormushev. Time Limits in Reinforcement Learning. ICML, 2018.
6. A. Y. Ng, D. Harada, S. Russell. Policy invariance under reward transformations. ICML, 1999.
