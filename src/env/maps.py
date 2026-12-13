import math
from typing import Sequence

import jax
import numpy as np
from jax import numpy as jnp

from env.tasks import BaseTaskSampler

PAD_POSITION = 1.0e3

_MOVES = np.array([[0, 1], [0, -1], [1, 0], [-1, 0], [1, 1], [1, -1], [-1, 1], [-1, -1]], dtype=np.int32)
_MOVE_LEN = np.linalg.norm(_MOVES, axis=1).astype(np.float32)


def _to_world(rows_cols: np.ndarray, height: int) -> np.ndarray:
    rows_cols = np.asarray(rows_cols, dtype=np.float32).reshape(-1, 2)
    return np.stack([rows_cols[:, 1], height - 1 - rows_cols[:, 0]], axis=1)


def _pad(arr: np.ndarray, size: int, fill: float) -> np.ndarray:
    out = np.full((size,) + arr.shape[1:], fill, dtype=np.float32)
    out[: len(arr)] = arr
    return out


def _value_iteration(free: np.ndarray, init: np.ndarray, weight: np.ndarray, cell: float) -> np.ndarray:
    free, weight = jnp.asarray(free), jnp.asarray(weight)
    h, w = free.shape
    lengths = jnp.asarray(_MOVE_LEN) * cell
    w_pad = jnp.pad(weight, 1, mode="edge")
    edge_cost = jnp.stack(
        [lengths[k] * 0.5 * (weight + w_pad[1 + dr : 1 + dr + h, 1 + dc : 1 + dc + w]) for k, (dr, dc) in enumerate(_MOVES)]
    )

    def relax(v):
        padded = jnp.pad(v, 1, constant_values=jnp.inf)
        neigh = jnp.stack([padded[1 + dr : 1 + dr + h, 1 + dc : 1 + dc + w] for dr, dc in _MOVES])
        best = jnp.min(neigh + edge_cost, axis=0)
        return jnp.where(free, jnp.minimum(v, best), jnp.inf)

    def cond(carry):
        v, v_prev, it = carry
        return jnp.logical_and(jnp.any(v != v_prev), it < h * w)

    def body(carry):
        v, _, it = carry
        return relax(v), v, it + 1

    v0 = jnp.where(free, jnp.asarray(init), jnp.inf)
    v, _, _ = jax.lax.while_loop(cond, body, (relax(v0), v0, 1))
    return np.asarray(v)


def _guidance(value: np.ndarray, temperature: float):
    h, w = value.shape
    padded = np.pad(value, 1, constant_values=np.inf)
    neigh = np.stack([padded[1 + dr : 1 + dr + h, 1 + dc : 1 + dc + w] for dr, dc in _MOVES])
    with np.errstate(invalid="ignore"):
        gain = (value[None] - neigh) / _MOVE_LEN[:, None, None]
    gain = np.where(np.isfinite(gain), gain, -np.inf)

    best = gain.max(axis=0)
    weights = np.exp((gain - np.where(np.isfinite(best), best, 0.0)[None]) / temperature)
    weights = np.where(np.isfinite(gain), weights, 0.0)
    move_xy = _MOVES[:, ::-1].astype(np.float32) / _MOVE_LEN[:, None]
    direction = np.einsum("khw,kd->hwd", weights, move_xy)
    norm = np.linalg.norm(direction, axis=-1, keepdims=True)
    direction = np.where(norm > 1e-6, direction / np.maximum(norm, 1e-6), 0.0).astype(np.float32)

    k = gain.argmax(axis=0)
    rows, cols = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    improves = best > 1e-6
    nr = np.where(improves, rows + _MOVES[k, 0], rows)
    nc = np.where(improves, cols + _MOVES[k, 1], cols)
    successor = (nr * w + nc).astype(np.int32)
    return direction, successor


class TaskBank:
    def __init__(
        self,
        map_ids: Sequence[int],
        field_scale: int = 4,
        collision_distance: float = 1.0,
        goal_radius: float = 1.0,
        guidance_temperature: float = 0.1,
        safe_distance: float = 1.75,
        proximity_cost: float = 3.0,
        perception_radius: float = 5.0,
    ):
        self.map_ids = tuple(int(m) for m in map_ids)
        self.field_scale = int(field_scale)
        tasks = [BaseTaskSampler(m) for m in self.map_ids]
        self.height, self.width = tasks[0].height, tasks[0].width
        assert all((t.height, t.width) == (self.height, self.width) for t in tasks), "maps must share a size"

        static = [_to_world(np.asarray(t.static_obstacles), self.height) for t in tasks]
        kinematic = [_to_world(np.asarray(t.kinematic_obstacles), self.height) for t in tasks]
        velocities = [np.asarray(t.kinematic_obst_velocities, dtype=np.float32).reshape(-1, 2) for t in tasks]
        self.num_static = max(len(s) for s in static)
        self.num_kinematic = max(1, max(len(k) for k in kinematic))

        self.static_obstacles = np.stack([_pad(s, self.num_static, PAD_POSITION) for s in static])
        self.static_mask = np.stack([np.arange(self.num_static) < len(s) for s in static])
        self.kinematic_obstacles = np.stack([_pad(k, self.num_kinematic, PAD_POSITION) for k in kinematic])
        self.kinematic_velocities = np.stack([_pad(v, self.num_kinematic, 0.0) for v in velocities])
        self.kinematic_mask = np.stack([np.arange(self.num_kinematic) < len(k) for k in kinematic])
        self.start_pos = np.concatenate([_to_world(np.asarray(t.agent_pos), self.height) for t in tasks])
        self.goal_pos = np.concatenate([_to_world(np.asarray(t.goal_pos), self.height) for t in tasks])
        fwd = np.stack([np.asarray(t.agent_forward_dir, dtype=np.float32) for t in tasks])
        self.start_yaw = np.arctan2(fwd[:, 1], fwd[:, 0]).astype(np.float32)

        s = self.field_scale
        hs, ws = self.height * s, self.width * s
        cy, cx = np.meshgrid((np.arange(hs) + 0.5) / s - 0.5, (np.arange(ws) + 0.5) / s - 0.5, indexing="ij")
        centers = np.stack([cx, cy], axis=-1).astype(np.float32)
        inflation = collision_distance - 0.5 * math.sqrt(2.0) / s

        fields, directions, successors = [], [], []
        for i in range(len(tasks)):
            obst = static[i]
            dist_obst = np.linalg.norm(centers[:, :, None, :] - obst[None, None], axis=-1).min(axis=-1)
            free = dist_obst >= inflation
            closeness = np.clip((safe_distance - dist_obst) / (safe_distance - inflation), 0.0, 1.0)
            weight = (1.0 + proximity_cost * closeness**2).astype(np.float32)
            dist_goal = np.linalg.norm(centers - self.goal_pos[i], axis=-1)
            init = np.where(dist_goal < goal_radius, dist_goal, np.inf).astype(np.float32)
            value = _value_iteration(free, init, weight, cell=1.0 / s)
            direction, successor = _guidance(value, guidance_temperature)
            finite = np.isfinite(value)
            value = np.where(finite, value, value[finite].max() + 1.0).astype(np.float32)
            fields.append(value)
            directions.append(direction)
            successors.append(successor)

        self._build_neighbour_lists(static, perception_reach=perception_radius + collision_distance)

        self.value_fields = np.stack(fields)
        self.guide_directions = np.stack(directions)
        self.successors = np.stack(successors)
        self.max_value = float(self.value_fields.max())

    def _build_neighbour_lists(self, static, perception_reach: float):
        cy, cx = np.meshgrid(np.arange(self.height), np.arange(self.width), indexing="ij")
        centers = np.stack([cx, cy], axis=-1).astype(np.float32)
        reach = perception_reach + 0.5 * math.sqrt(2.0)
        near = [np.linalg.norm(centers[:, :, None] - s[None, None], axis=-1) <= reach for s in static]
        self.num_near_static = int(max(n.sum(-1).max() for n in near))
        idx = np.zeros((len(static), self.height, self.width, self.num_near_static), dtype=np.int32)
        mask = np.zeros(idx.shape, dtype=bool)
        for m, n in enumerate(near):
            for r in range(self.height):
                for c in range(self.width):
                    found = np.flatnonzero(n[r, c])
                    idx[m, r, c, : len(found)] = found
                    mask[m, r, c, : len(found)] = True
        self.near_static = idx
        self.near_static_mask = mask

    @property
    def num_maps(self) -> int:
        return len(self.map_ids)

    def index_of(self, map_id: int) -> int:
        return self.map_ids.index(int(map_id))

    def cell_index(self, pos: jnp.ndarray):
        s = self.field_scale
        col = jnp.clip(jnp.floor((pos[..., 0] + 0.5) * s), 0, self.width * s - 1).astype(jnp.int32)
        row = jnp.clip(jnp.floor((pos[..., 1] + 0.5) * s), 0, self.height * s - 1).astype(jnp.int32)
        return row, col

    def cell_center(self, row, col) -> jnp.ndarray:
        s = self.field_scale
        return jnp.stack([(col + 0.5) / s - 0.5, (row + 0.5) / s - 0.5], axis=-1)

    def __hash__(self):
        return id(self)

    def __eq__(self, other):
        return self is other
