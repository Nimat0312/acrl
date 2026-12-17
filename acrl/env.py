"""Clean Gym environment for Complex Coverage Path Planning (CCPP).

Implements the CMDP observation, recursive path memory, reward shaping, and
energy-based traversal cost described in Sections 3 and 4.3 and Appendix C.
Compatible with Gym 0.21 / Stable-Baselines3 1.6.2.
"""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Sequence

import cv2
import gym
import numpy as np
from gym import spaces

from .generator import CCPPInstance


def discrete_total_variation(coverage_map: np.ndarray) -> float:
    """Discrete anisotropic total variation V(C_t) = sum |d_x C| + sum |d_y C|."""
    c = coverage_map.astype(np.float32, copy=False)
    return float(np.abs(np.diff(c, axis=0)).sum() + np.abs(np.diff(c, axis=1)).sum())


def power_cost(linear_vel: float, heading: float, current_uv: np.ndarray, a0: float, a1: float, a2: float) -> float:
    """Instantaneous power P(V_r) with V_r = ||v_agent - omega(p_t)||_2 (Eq. 20).

    Grid convention: position is [row, col], heading 0 points along +row, and
    flow vectors are [u, v] = [x-velocity (col), y-velocity (row)].
    """
    vx = linear_vel * math.sin(heading)  # col component
    vy = linear_vel * math.cos(heading)  # row component
    vr = math.hypot(vx - float(current_uv[0]), vy - float(current_uv[1]))
    return float(a0 + a1 * vr + a2 * vr * vr)


def baseline_power(linear_vel: float, a0: float, a1: float, a2: float) -> float:
    """Static-baseline power without environmental forcing: P(||v_agent||)."""
    speed = abs(linear_vel)
    return float(a0 + a1 * speed + a2 * speed * speed)


class CCPPEnv(gym.Env):
    """Online CCPP environment with PAR observations and paper-exact rewards."""

    metadata = {"render.modes": ["human", "rgb_array"]}

    def __init__(
        self,
        instance_source: Callable[[], CCPPInstance] | Sequence[CCPPInstance],
        input_size: int = 32,
        num_maps: int = 2,
        scale_factor: int = 4,
        meters_per_pixel: float = 1.0,
        step_size: float = 0.5,
        max_lin_vel: float = 0.26 / 0.0375,
        max_ang_vel: float = 1.0,
        constant_lin_vel: bool = False,
        steering_limits_lin_vel: bool = False,
        coverage_radius: float = 4.0,
        goal_coverage: float = 0.90,
        max_non_new_steps: int = 1000,
        max_episode_steps: Optional[int] = None,
        obstacle_dilation: int = 9,
        path_memory_decay: float = 0.95,
        lambda_eff: float = 3.0,
        lambda_area: float = 1.0,
        lambda_tv_global: float = 1.0,
        lambda_tv_inc: float = 1.0,
        collision_penalty: float = 10.0,
        constant_cost: float = 0.1,
        # Unit-consistent power coefficients for 1 m/px and mu=4 m (equivalent to
        # a=(0.5303, -4.4497, 18.4836) at the repo's 0.0375 m/px scale with v scaled by 1/0.0375).
        a0: float = 0.5303,
        a1: float = -4.4497 * 0.0375,
        a2: float = 18.4836 * 0.0375**2,
        reward_scale: float = 1.0,
        deterministic: bool = False,
        seed: Optional[int] = None,
    ):
        super().__init__()
        self.reward_scale = float(reward_scale)
        self.instance_source = instance_source
        self.input_size = int(input_size)
        self.num_maps = int(num_maps)
        self.scale_factor = int(scale_factor)
        self.meters_per_pixel = float(meters_per_pixel)
        self.pixels_per_meter = 1.0 / self.meters_per_pixel
        self.step_size = float(step_size)
        self.max_lin_vel = float(max_lin_vel)
        self.max_ang_vel = float(max_ang_vel)
        self.constant_lin_vel = bool(constant_lin_vel)
        self.steering_limits_lin_vel = bool(steering_limits_lin_vel)
        self.coverage_radius = float(coverage_radius)
        self.goal_coverage = float(goal_coverage)
        self.max_non_new_steps = int(max_non_new_steps)
        self.max_episode_steps = max_episode_steps
        self.obstacle_dilation = int(obstacle_dilation)
        self.path_memory_decay = float(path_memory_decay)
        self.lambda_eff = float(lambda_eff)
        self.lambda_area = float(lambda_area)
        self.lambda_tv_global = float(lambda_tv_global)
        self.lambda_tv_inc = float(lambda_tv_inc)
        self.collision_penalty = float(collision_penalty)
        self.constant_cost = float(constant_cost)
        self.a0, self.a1, self.a2 = float(a0), float(a1), float(a2)
        self.deterministic = bool(deterministic)
        self.rng = np.random.default_rng(seed)

        act_dim = 1 if self.constant_lin_vel else 2
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(act_dim,), dtype=np.float32)
        self.observation_space = spaces.Dict(
            {
                "hard_maps": spaces.Box(0.0, 1.0, shape=(self.num_maps, self.input_size, self.input_size), dtype=np.float32),
                "soft_maps": spaces.Box(0.0, 1.0, shape=(self.num_maps, 2, self.input_size, self.input_size), dtype=np.float32),
                "current_u": spaces.Box(-np.inf, np.inf, shape=(self.num_maps, self.input_size, self.input_size), dtype=np.float32),
                "current_v": spaces.Box(-np.inf, np.inf, shape=(self.num_maps, self.input_size, self.input_size), dtype=np.float32),
            }
        )

        self.instance: Optional[CCPPInstance] = None
        self.trajectory: List[np.ndarray] = []
        self._instances_cycle: Optional[List[CCPPInstance]] = None
        if isinstance(instance_source, Sequence) and not callable(instance_source):
            self._instances_cycle = list(instance_source)
            self._cycle_idx = 0

    # ------------------------------------------------------------------ core API
    def seed(self, seed: Optional[int] = None):
        self.rng = np.random.default_rng(seed)
        return [seed]

    def set_instances(self, instances: Sequence[CCPPInstance]) -> None:
        """Update the active instance pool (used when the curriculum advances)."""
        self._instances_cycle = list(instances)
        self._cycle_idx = 0
        self.instance_source = self._instances_cycle

    def _next_instance(self) -> CCPPInstance:
        if self._instances_cycle is not None:
            inst = self._instances_cycle[self._cycle_idx % len(self._instances_cycle)]
            self._cycle_idx += 1
            return inst
        return self.instance_source()  # type: ignore[misc]

    def reset(self):
        from scipy import ndimage

        inst = self._next_instance()
        self.instance = inst
        ws = inst.workspace.astype(bool)
        self.size_p = int(ws.shape[0])
        self.known_obstacle_map = (~ws).astype(np.float32)
        if self.obstacle_dilation > 1:
            kernel = np.ones((self.obstacle_dilation, self.obstacle_dilation), dtype=np.uint8)
            self.dilated_obstacles = cv2.dilate(self.known_obstacle_map, kernel, iterations=1) > 0
        else:
            self.dilated_obstacles = self.known_obstacle_map > 0

        # Snap start to the nearest collision-free cell if dilation covered the sampled pose.
        start_rc = np.array([inst.start_row, inst.start_col], dtype=np.float64)
        if self._check_collision(start_rc):
            free_rc = np.argwhere(~self.dilated_obstacles)
            if len(free_rc) > 0:
                nearest = free_rc[np.argmin(np.sum((free_rc - start_rc) ** 2, axis=1))]
                start_rc = nearest.astype(np.float64)

        # Target coverage is the connected free-space component reachable from the start pose,
        # so dilation-disconnected pockets never make 90%/95% coverage mathematically impossible.
        nav_free = ~self.dilated_obstacles
        labels, _ = ndimage.label(nav_free, structure=np.ones((3, 3), dtype=int))
        sr, sc = int(round(start_rc[0])), int(round(start_rc[1]))
        start_label = labels[sr, sc]
        self.free_space = labels == start_label if start_label > 0 else nav_free
        self.free_space_pixels = max(int(self.free_space.sum()), 1)

        self.coverage_map = np.zeros_like(self.known_obstacle_map)
        self.path_memory = np.zeros_like(self.known_obstacle_map)
        self.position_p = start_rc
        self.heading = float(inst.start_heading)
        self.trajectory = [self.position_p.copy()]
        self.elapsed_steps = 0
        self.non_new_steps = 0
        self.num_collisions = 0
        self.total_energy = 0.0
        self.current_tv = 0.0
        self.coverage_in_pixels = 0
        self._mark_initial_coverage()

        self.metrics = {
            "cost_to_90": None,
            "steps_to_90": None,
            "cost_to_95": None,
            "steps_to_95": None,
        }
        return self._get_observation()

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64).reshape(-1), -1.0, 1.0)
        if self.constant_lin_vel:
            throttle, steering = 1.0, float(action[0])
        else:
            throttle, steering = float(action[0]), float(action[1])
        if self.steering_limits_lin_vel:
            throttle *= 1.0 - abs(steering)
        lin_vel = throttle * self.max_lin_vel
        ang_vel = steering * self.max_ang_vel

        old_pos = self.position_p.copy()
        new_heading = (self.heading + ang_vel * self.step_size) % (2.0 * math.pi)
        inter_heading = self.heading + 0.5 * ang_vel * self.step_size
        new_pos = old_pos + lin_vel * self.step_size * np.array([math.cos(inter_heading), math.sin(inter_heading)])

        collided = self._check_collision(new_pos)
        # Heading always updates (agent can rotate away from a wall while position is blocked).
        self.heading = new_heading
        if collided:
            self.num_collisions += 1
            new_pos = old_pos
        else:
            self.position_p = new_pos

        # Update coverage and newly covered free area A_new(t).
        new_disc = self._rasterize_disc(self.position_p)
        new_trail = self._rasterize_trail(old_pos, self.position_p)
        footprint = np.maximum(new_disc, new_trail)
        newly_covered = (footprint > 0) & (self.coverage_map == 0) & self.free_space
        newly_sum = int(newly_covered.sum())
        self.coverage_map[footprint > 0] = 1.0
        self.coverage_in_pixels = int(((self.coverage_map > 0) & self.free_space).sum())
        a_new_m2 = newly_sum * self.meters_per_pixel**2

        # Recursive path memory: Y_{t+1} = Gamma * Y_t + I(||x - p_{t+1}|| <= mu) (Eq. 24).
        self.path_memory *= self.path_memory_decay
        self.path_memory[new_disc > 0] += 1.0

        # Coverage ratio and stagnation tracking.
        coverage_ratio = self.coverage_in_pixels / float(self.free_space_pixels)
        if newly_sum > 0:
            self.non_new_steps = 0
        else:
            self.non_new_steps += 1
        self.elapsed_steps += 1
        self.trajectory.append(self.position_p.copy())

        # Energy / traversal cost e(a_t, omega_t) and e_base(a_t) (Eqs. 4, 20, 33).
        flow_t = self.instance.flow[min(self.elapsed_steps - 1, self.instance.flow.shape[0] - 1)]
        r, c = int(np.clip(round(self.position_p[0]), 0, self.size_p - 1)), int(np.clip(round(self.position_p[1]), 0, self.size_p - 1))
        e_actual = power_cost(lin_vel, self.heading, flow_t[r, c], self.a0, self.a1, self.a2) * self.step_size
        e_base = baseline_power(lin_vel, self.a0, self.a1, self.a2) * self.step_size
        self.total_energy += e_actual
        r_eff = e_base - e_actual

        # Coverage shaping reward components (Eqs. 27-32).
        max_swept = max(2.0 * self.coverage_radius * self.max_lin_vel * self.step_size, 1e-6)
        r_area = self.lambda_area * a_new_m2 / max_swept

        new_tv = discrete_total_variation(self.coverage_map)
        a_covered_m2 = self.coverage_in_pixels * self.meters_per_pixel**2
        tv_norm = max(math.sqrt(a_covered_m2), 1e-6)
        r_tv_global = -self.lambda_tv_global * new_tv / tv_norm
        r_tv_inc = -self.lambda_tv_inc * (new_tv - self.current_tv) / tv_norm
        self.current_tv = new_tv

        r_coll = -self.collision_penalty if collided else 0.0
        r_const = -self.constant_cost
        r_cov = r_area + r_tv_global + r_tv_inc + r_coll + r_const
        reward = float(self.reward_scale * (r_cov + self.lambda_eff * r_eff))

        done = False
        if coverage_ratio >= 0.90 and self.metrics["cost_to_90"] is None:
            self.metrics["cost_to_90"] = self.total_energy
            self.metrics["steps_to_90"] = self.elapsed_steps
        if coverage_ratio >= 0.95 and self.metrics["cost_to_95"] is None:
            self.metrics["cost_to_95"] = self.total_energy
            self.metrics["steps_to_95"] = self.elapsed_steps
        if coverage_ratio >= self.goal_coverage:
            done = True
        elif self.non_new_steps >= self.max_non_new_steps:
            done = True
        elif self.max_episode_steps is not None and self.elapsed_steps >= self.max_episode_steps:
            done = True

        truncated = bool(
            done
            and self.max_episode_steps is not None
            and self.elapsed_steps >= self.max_episode_steps
            and coverage_ratio < self.goal_coverage
        )
        info = {
            "coverage_ratio": coverage_ratio,
            "collision": collided,
            "num_collisions": self.num_collisions,
            "energy": e_actual,
            "total_energy": self.total_energy,
            "r_cov": r_cov,
            "r_eff": r_eff,
            "r_area": r_area,
            "r_tv_global": r_tv_global,
            "r_tv_inc": r_tv_inc,
            "r_coll": r_coll,
            "r_const": r_const,
            "cost_to_90": self.metrics["cost_to_90"],
            "cost_to_95": self.metrics["cost_to_95"],
            "steps_to_90": self.metrics["steps_to_90"],
            "steps_to_95": self.metrics["steps_to_95"],
            "tbc": self.instance.tbc,
            "shc": self.instance.shc,
            "TimeLimit.truncated": truncated,
        }
        return self._get_observation(), reward, done, info

    def render(self, mode="rgb_array"):
        rgb = np.zeros((self.size_p, self.size_p, 3), dtype=np.uint8)
        rgb[self.known_obstacle_map > 0] = (70, 70, 70)
        rgb[self.free_space] = (225, 225, 225)
        rgb[self.coverage_map > 0] = (90, 170, 240)
        traj = np.array(self.trajectory, dtype=np.int32)
        for i in range(1, len(traj)):
            cv2.line(rgb, (int(traj[i - 1, 1]), int(traj[i - 1, 0])), (int(traj[i, 1]), int(traj[i, 0])), (30, 60, 120), 1)
        cv2.circle(rgb, (int(traj[0, 1]), int(traj[0, 0])), 3, (220, 40, 40), -1)
        cv2.circle(rgb, (int(self.position_p[1]), int(self.position_p[0])), 4, (30, 40, 220), -1)
        return rgb

    # ------------------------------------------------------------- internal helpers
    def _check_collision(self, pos: np.ndarray) -> bool:
        r = self.coverage_radius * self.pixels_per_meter
        if pos[0] < r or pos[1] < r or pos[0] >= self.size_p - r or pos[1] >= self.size_p - r:
            return True
        row, col = int(round(pos[0])), int(round(pos[1]))
        if 0 <= row < self.size_p and 0 <= col < self.size_p and self.dilated_obstacles[row, col]:
            return True
        return False

    def _rasterize_disc(self, pos: np.ndarray) -> np.ndarray:
        canvas = np.zeros((self.size_p, self.size_p), dtype=np.uint8)
        center = (int(round(pos[1])), int(round(pos[0])))
        cv2.circle(canvas, center, max(1, int(round(self.coverage_radius * self.pixels_per_meter))), 1, thickness=cv2.FILLED)
        return canvas

    def _rasterize_trail(self, old_pos: np.ndarray, new_pos: np.ndarray) -> np.ndarray:
        delta = new_pos - old_pos
        length = float(np.hypot(delta[0], delta[1]))
        if length < 1e-5:
            return np.zeros((self.size_p, self.size_p), dtype=np.uint8)
        orth = np.array([-delta[1], delta[0]]) * (self.coverage_radius * self.pixels_per_meter / length)
        pts = np.array(
            [
                [old_pos[1] + orth[1], old_pos[0] + orth[0]],
                [new_pos[1] + orth[1], new_pos[0] + orth[0]],
                [new_pos[1] - orth[1], new_pos[0] - orth[0]],
                [old_pos[1] - orth[1], old_pos[0] - orth[0]],
            ],
            dtype=np.int32,
        )
        canvas = np.zeros((self.size_p, self.size_p), dtype=np.uint8)
        cv2.fillConvexPoly(canvas, pts, 1)
        return canvas

    def _mark_initial_coverage(self) -> None:
        disc = self._rasterize_disc(self.position_p)
        self.coverage_map[disc > 0] = 1.0
        self.path_memory[disc > 0] = 1.0
        self.coverage_in_pixels = int((self.coverage_map > 0).astype(bool).__and__(self.free_space).sum())
        self.current_tv = discrete_total_variation(self.coverage_map)

    def _get_transform_matrix(self, scale: int) -> np.ndarray:
        t1 = np.eye(3)
        t1[0, 2] = -self.position_p[1] / scale
        t1[1, 2] = -self.position_p[0] / scale
        rot = np.eye(3)
        rot[:2] = cv2.getRotationMatrix2D(center=(0, 0), angle=90.0 - float(self.heading * 180.0 / math.pi), scale=1.0)
        t2 = np.eye(3)
        t2[0, 2] = self.input_size / 2.0
        t2[1, 2] = self.input_size / 2.0
        return t2 @ rot @ t1

    def _get_relative_map(self, world_map: np.ndarray, pad_value: float, scale: int, interpolation: int) -> np.ndarray:
        resized = cv2.resize(
            world_map.astype(np.float32),
            (int(0.5 + self.size_p / scale),) * 2,
            interpolation=cv2.INTER_AREA if scale > 1 else cv2.INTER_NEAREST,
        )
        return cv2.warpAffine(
            resized,
            self._get_transform_matrix(scale)[:2],
            dsize=(self.input_size, self.input_size),
            flags=interpolation,
            borderValue=pad_value,
        )

    def _get_observation(self) -> Dict[str, np.ndarray]:
        hard = np.zeros((self.num_maps, self.input_size, self.input_size), dtype=np.float32)
        soft = np.zeros((self.num_maps, 2, self.input_size, self.input_size), dtype=np.float32)
        cur_u = np.zeros((self.num_maps, self.input_size, self.input_size), dtype=np.float32)
        cur_v = np.zeros((self.num_maps, self.input_size, self.input_size), dtype=np.float32)

        # Bounded recency encoding of Y_t in [0, 1): Y_t / (1 + Y_t).
        y_encoded = self.path_memory / (1.0 + self.path_memory)
        flow_t = self.instance.flow[min(self.elapsed_steps, self.instance.flow.shape[0] - 1)]
        flow_u = np.where(self.known_obstacle_map > 0, 0.0, flow_t[..., 0])
        flow_v = np.where(self.known_obstacle_map > 0, 0.0, flow_t[..., 1])
        # Rotate flow vectors [u, v] = [x, y] into the agent-centered egocentric frame.
        rot = self._get_transform_matrix(1)[:2, :2].astype(np.float32)
        ego_u = rot[0, 0] * flow_u + rot[0, 1] * flow_v
        ego_v = rot[1, 0] * flow_u + rot[1, 1] * flow_v

        for z in range(self.num_maps):
            scale = self.scale_factor**z
            hard[z] = self._get_relative_map(self.known_obstacle_map, 1.0, scale, cv2.INTER_AREA)
            soft[z, 0] = self._get_relative_map(self.coverage_map, 0.0, scale, cv2.INTER_AREA)
            soft[z, 1] = self._get_relative_map(y_encoded, 0.0, scale, cv2.INTER_AREA)
            cur_u[z] = self._get_relative_map(ego_u, 0.0, scale, cv2.INTER_LINEAR)
            cur_v[z] = self._get_relative_map(ego_v, 0.0, scale, cv2.INTER_LINEAR)

        return {
            "hard_maps": np.clip(hard, 0.0, 1.0).astype(np.float32),
            "soft_maps": np.clip(soft, 0.0, 1.0).astype(np.float32),
            "current_u": cur_u.astype(np.float32),
            "current_v": cur_v.astype(np.float32),
        }
