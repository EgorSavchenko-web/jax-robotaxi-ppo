import math
import os
from typing import Callable, Optional

import jax
import numpy as np
from jax import numpy as jnp

from env.robotaxi import RobotaxiEnv, RobotaxiParams, RobotaxiState
from utils.renderer import BLUE, DARK_GRAY, GREEN, RED, WHITE, YELLOW, PygameFrontend

Policy = Callable[[jax.Array, object, RobotaxiState], jax.Array]

HUD_HEIGHT = 80
CAR_COLOR = (40, 90, 200)
WHEEL_COLOR = (20, 20, 20)
PATH_COLOR = (90, 140, 255)
OUTCOME_COLORS = {"GOAL": (40, 170, 70), "CRASH": (210, 50, 50), "TIMEOUT": (200, 150, 30)}


class RobotaxiFrontend(PygameFrontend):
    def __init__(
        self,
        env_params: RobotaxiParams,
        init_state: Optional[RobotaxiState] = None,
        policy: Optional[Policy] = None,
        map_idx: Optional[int] = None,
        randomize: bool = True,
        seed: int = 0,
        headless: bool = False,
        cell_size: int = 40,
        interp: int = 3,
    ):
        if headless:
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
            os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
        import pygame

        self.pg = pygame
        pygame.init()
        self.params = env_params
        self.init_state = init_state
        self.policy = policy
        self.interp = max(1, interp)
        self.height, self.width = env_params.map_height_width
        self.CELL_SIZE = cell_size
        self.COLLIDER_RADIUS_PX = cell_size // 2
        self.OBSTACLE_SIDE_PX = cell_size
        self.screen = pygame.display.set_mode((self.width * cell_size, self.height * cell_size + HUD_HEIGHT))
        pygame.display.set_caption("Robotaxi")
        self.font = pygame.font.SysFont("dejavusans,arial", 16)
        self.big_font = pygame.font.SysFont("dejavusans,arial", 40, bold=True)
        self.clock = pygame.time.Clock()

        bank = env_params.tasks
        self._successors = np.asarray(bank.successors)
        self._field_scale = bank.field_scale
        self._static_mask = np.asarray(bank.static_mask)
        self._kin_mask = np.asarray(bank.kinematic_mask)

        self._step = jax.jit(lambda k, s, a: RobotaxiEnv.step(k, s, a, env_params))
        if init_state is not None:
            self._reset = jax.jit(lambda k: RobotaxiEnv.reset(k, env_params, init_state))
        elif map_idx is not None:
            def reset_on_map(k):
                state = RobotaxiEnv._initial_state(k, jnp.asarray(map_idx), env_params, randomize=randomize)
                return RobotaxiEnv.get_observation(state, env_params), state

            self._reset = jax.jit(reset_on_map)
        elif randomize:
            self._reset = jax.jit(lambda k: RobotaxiEnv.reset(k, env_params, None))
        else:
            def reset_nominal(k):
                idx = jax.random.randint(k, (), 0, env_params.tasks.num_maps)
                state = RobotaxiEnv._initial_state(k, idx, env_params, randomize=False)
                return RobotaxiEnv.get_observation(state, env_params), state

            self._reset = jax.jit(reset_nominal)
        self._rays = jax.jit(lambda s, o: RobotaxiEnv.ray_vectors(s, o, env_params))
        self.key = jax.random.PRNGKey(seed)
        self.restart()

    def restart(self):
        self.key, k = jax.random.split(self.key)
        self.obs, self.state = self._reset(k)
        self.prev_state = self.state
        self.episode_return = 0.0
        self.last_reward = 0.0
        self.outcome = None

    def advance(self, action=None):
        self.key, k_act, k_step = jax.random.split(self.key, 3)
        if action is None:
            action = self.policy(k_act, self.obs, self.state)
        self.prev_state = self.state
        self.obs, self.state, reward, done, info = self._step(k_step, self.state, jnp.asarray(action))
        self.last_reward = float(reward)
        self.episode_return += self.last_reward
        if bool(done):
            self.outcome = "GOAL" if bool(info["goal"]) else "CRASH" if bool(info["collision"]) else "TIMEOUT"
        return bool(done)

    def _px(self, xy):
        c = self.CELL_SIZE
        return int(round((xy[0] + 0.5) * c)), int(round((self.height - 0.5 - xy[1]) * c))

    def _view(self, alpha: float):
        s0, s1 = self.prev_state, self.state
        if int(s1.time) == 0 or int(s0.map_idx) != int(s1.map_idx):
            s0 = s1
        lerp = lambda a, b: (1 - alpha) * np.asarray(a) + alpha * np.asarray(b)
        kin0, kin1 = np.asarray(s0.kinematic_obstacles), np.asarray(s1.kinematic_obstacles)
        wrapped = np.linalg.norm(kin1 - kin0, axis=1, keepdims=True) > 1.0
        dyaw = (float(s1.vehicle.yaw) - float(s0.vehicle.yaw) + math.pi) % (2 * math.pi) - math.pi
        return {
            "pos": lerp(s0.agent_pos, s1.agent_pos),
            "yaw": float(s0.vehicle.yaw) + alpha * dyaw,
            "steer": float(lerp(s0.vehicle.steer, s1.vehicle.steer)),
            "kin": np.where(wrapped, kin1, lerp(kin0, kin1)),
        }

    def _trace_path(self, pos, map_idx, max_len=400):
        s = self._field_scale
        succ = self._successors[map_idx]
        h, w = succ.shape
        r = int(np.clip(np.floor((pos[1] + 0.5) * s), 0, h - 1))
        c = int(np.clip(np.floor((pos[0] + 0.5) * s), 0, w - 1))
        flat, pts = r * w + c, []
        for _ in range(max_len):
            pts.append(((flat % w + 0.5) / s - 0.5, (flat // w + 0.5) / s - 0.5))
            nxt = int(succ.flat[flat])
            if nxt == flat:
                break
            flat = nxt
        return pts

    def _draw_car(self, pos, yaw, steer):
        pg, c = self.pg, self.CELL_SIZE
        vp = self.params.vehicle
        unit = 1.0 / vp.meters_per_unit
        fwd = np.array([math.cos(yaw), math.sin(yaw)])
        left = np.array([-fwd[1], fwd[0]])

        circle = pg.Surface((c, c), pg.SRCALPHA)
        pg.draw.circle(circle, (*BLUE, 60), (c // 2, c // 2), c // 2)
        center = self._px(pos)
        self.screen.blit(circle, (center[0] - c // 2, center[1] - c // 2))

        def rect(mid, direction, length, width):
            side = np.array([-direction[1], direction[0]])
            corners = [mid + sx * length / 2 * direction + sy * width / 2 * side for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
            return [self._px(p) for p in corners]

        wheel_len, wheel_w = 0.7 * unit, 0.25 * unit
        steer_dir = np.array([math.cos(yaw + steer), math.sin(yaw + steer)])
        for axle, direction in ((vp.l_front * unit, steer_dir), (-vp.l_rear * unit, fwd)):
            for side in (1, -1):
                mid = pos + axle * fwd + side * 0.8 * unit * left
                pg.draw.polygon(self.screen, WHEEL_COLOR, rect(mid, direction, wheel_len, wheel_w))
        pg.draw.polygon(self.screen, CAR_COLOR, rect(pos, fwd, 0.9, 0.42))
        pg.draw.line(self.screen, YELLOW, center, self._px(pos + 0.45 * fwd), 3)

    def _draw_hud(self, view):
        pg = self.pg
        top = self.height * self.CELL_SIZE
        pg.draw.rect(self.screen, (25, 25, 30), (0, top, self.screen.get_width(), HUD_HEIGHT))
        veh = self.state.vehicle
        speed = math.hypot(float(veh.v_x), float(veh.v_y)) * 3.6
        map_id = self.params.tasks.map_ids[int(self.state.map_idx)]
        t = int(self.state.time) * self.params.step_size
        line1 = f"map {map_id}   t = {t:4.1f} s   speed {speed:5.1f} km/h   steer {math.degrees(view['steer']):+5.1f} deg"
        line2 = f"reward {self.last_reward:+6.2f}   return {self.episode_return:+7.2f}"
        self.screen.blit(self.font.render(line1, True, WHITE), (12, top + 12))
        self.screen.blit(self.font.render(line2, True, WHITE), (12, top + 44))
        if self.outcome is not None:
            label = self.big_font.render(self.outcome, True, OUTCOME_COLORS[self.outcome])
            self.screen.blit(label, (self.screen.get_width() - label.get_width() - 16, top + 18))

    def draw(self, alpha: float = 1.0):
        pg, c = self.pg, self.CELL_SIZE
        view = self._view(alpha)
        idx = int(self.state.map_idx)
        self.screen.fill(WHITE)

        path = self._trace_path(view["pos"], idx)
        if len(path) > 1:
            pg.draw.lines(self.screen, PATH_COLOR, False, [self._px(p) for p in path], 3)

        for p in np.asarray(self.state.static_obstacles)[self._static_mask[idx]]:
            self.draw_square_with_striped_circle(self._px(p), self.OBSTACLE_SIDE_PX, self.COLLIDER_RADIUS_PX, DARK_GRAY)
        for p in view["kin"][self._kin_mask[idx]]:
            self.draw_square_with_striped_circle(self._px(p), self.OBSTACLE_SIDE_PX, self.COLLIDER_RADIUS_PX, RED)
        pg.draw.circle(self.screen, GREEN, self._px(np.asarray(self.state.goal_pos)), self.COLLIDER_RADIUS_PX)

        rays = np.asarray(self._rays(self.state, self.obs))
        agent_rc = (self.height - 1 - view["pos"][1], view["pos"][0])
        self.draw_rays_transparent(self.screen, agent_rc, np.stack([-rays[:, 1], rays[:, 0]], axis=1), c)

        self._draw_car(view["pos"], view["yaw"], view["steer"])
        self._draw_hud(view)

    def frame(self) -> np.ndarray:
        return np.transpose(self.pg.surfarray.array3d(self.screen), (1, 0, 2))

    def keyboard_action(self):
        pg = self.pg
        keys = pg.key.get_pressed()
        throttle = float(keys[pg.K_w] or keys[pg.K_UP]) - float(keys[pg.K_s] or keys[pg.K_DOWN])
        steer = float(keys[pg.K_a] or keys[pg.K_LEFT]) - float(keys[pg.K_d] or keys[pg.K_RIGHT])
        return np.array([throttle, steer], dtype=np.float32)

    def run(self):
        pg = self.pg
        fps = self.params.fps * self.interp
        pause_frames = 0
        while True:
            for event in pg.event.get():
                if event.type == pg.QUIT or (event.type == pg.KEYDOWN and event.key == pg.K_ESCAPE):
                    pg.quit()
                    return
                if event.type == pg.KEYDOWN and event.key == pg.K_r:
                    self.restart()
            if self.outcome is not None:
                pause_frames += 1
                if pause_frames > fps:
                    pause_frames = 0
                    self.restart()
                self.draw()
                pg.display.flip()
                self.clock.tick(fps)
                continue
            self.advance(None if self.policy is not None else self.keyboard_action())
            for i in range(1, self.interp + 1):
                self.draw(i / self.interp)
                pg.display.flip()
                self.clock.tick(fps)

    def record(self, episodes: int = 1, hold_seconds: float = 1.0, max_frames: int = 20_000):
        frames = []
        hold = int(hold_seconds * self.params.fps * self.interp)
        for ep in range(episodes):
            if ep > 0:
                self.restart()
            self.draw()
            frames.append(self.frame())
            done = False
            while not done and len(frames) < max_frames:
                done = self.advance()
                for i in range(1, self.interp + 1):
                    self.draw(i / self.interp)
                    frames.append(self.frame())
            frames.extend([frames[-1]] * hold)
        return frames
