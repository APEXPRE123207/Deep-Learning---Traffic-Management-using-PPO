"""
traffic_env.py  –  Phase 2 PPO Environment Wrapper
====================================================
Wraps the existing traffic simulation in a Gym-style interface so the PPO
agent can interact with it via  reset() / step() / get_observation().

State vector (per intersection, 4 intersections in 2×2 grid)
-------------------------------------------------------------
  [0-3]  queue_N/S/E/W  – vehicles waiting in each approach lane  (norm. 0-1)
  [4]    current_phase  – 1.0 = NS_GREEN, 0.0 = EW_GREEN
  [5]    switch_timer   – 1.0 = mid yellow, 0.0 = stable
  [6-9]  amb_N/S/E/W    – ambulance present in approach         (0 or 1)
  
  Total: 10 features × 4 intersections = 40-dim observation

Action space:  MultiDiscrete [2] × n_intersections
  0 = keep current phase
  1 = trigger phase switch (ignored if intersection already switching)
"""

import os
import numpy as np

# ── Headless pygame setup (set BEFORE any pygame import) ──────────────────────
def _enable_headless():
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")


class TrafficEnv:
    """Gym-compatible environment wrapping SimulationManager."""

    # ── tuneable constants ────────────────────────────────────────────────────
    ACTION_REPEAT   = 30      # simulation frames per agent step  (~0.5 s at 60 fps)
    MAX_STEPS       = 2_000   # max agent steps per episode
    QUEUE_HORIZON   = 250     # pixel radius to count queued vehicles
    AMB_HORIZON     = 400     # pixel radius to detect an ambulance

    REWARD_SCALE    = 0.05    # multiply avg_wait penalty
    IMPROVE_BONUS   = 0.3     # reward for reducing avg wait
    AMB_MOVING_BON  = 0.4   # increase to make agent more eager to keep ambs moving
    AMB_WAITING_PEN = 0.8   # increase to make agent more afraid of blocking ambs
    GAMEOVER_PEN    = 150.0   # terminal penalty

    def __init__(self, headless: bool = True):
        self.headless = headless
        if headless:
            _enable_headless()

        import pygame
        self._pygame = pygame
        pygame.init()

        if headless:
            self._screen = pygame.Surface((800, 800))
        else:
            from settings import SCREEN_WIDTH, SCREEN_HEIGHT
            self._screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))

        self._build_sim()

    # ─────────────────────────────────────────────────────────────────────────
    def _build_sim(self):
        from simulation_manager import SimulationManager
        self.sim = SimulationManager()
        self.n_intersections = len(self.sim.road_network.intersections)
        self.obs_size        = self.n_intersections * 10
        self.action_size     = self.n_intersections   # each in {0,1}
        self._step_count     = 0

    # ── Gym API ───────────────────────────────────────────────────────────────
    def reset(self) -> np.ndarray:
        """Start a new episode and return the initial observation."""
        self._build_sim()
        return self.get_observation()

    def step(self, actions: np.ndarray):
        """
        Apply actions, advance simulation, return (obs, reward, done, info).

        Parameters
        ----------
        actions : array-like of int, shape (n_intersections,)
            0 = keep phase, 1 = switch phase
        """
        # ── apply actions ────────────────────────────────────────────────────
        for i, act in enumerate(actions):
            if int(act) == 1:
                inter = self.sim.road_network.intersections[i]
                if not inter.switching:
                    inter.switch_phase()

        prev_wait = self.sim.avg_wait_time

        # ── advance simulation ───────────────────────────────────────────────
        for _ in range(self.ACTION_REPEAT):
            self.sim.update()
            self.sim.draw(self._screen)       # draw always (headless surface or real window)
            if not self.headless:
                self._pygame.event.pump()     # keep OS window responsive
                self._pygame.display.flip()   # actually show the frame
                self.sim.clock.tick(60)       # cap at 60 fps

        self._step_count += 1

        # ── reward ────────────────────────────────────────────────────────────
        reward = self._compute_reward(prev_wait)

        # ── termination ───────────────────────────────────────────────────────
        done = self.sim.game_over or self._step_count >= self.MAX_STEPS

        obs  = self.get_observation()
        info = {
            "avg_wait"    : self.sim.avg_wait_time,
            "n_vehicles"  : len(self.sim.vehicles),
            "step"        : self._step_count,
        }
        return obs, reward, done, info

    # ── observation builder ───────────────────────────────────────────────────
    def get_observation(self) -> np.ndarray:
        vec = []
        for inter in self.sim.road_network.intersections:
            # queues (4 directions)
            for d in ("N", "S", "E", "W"):
                vec.append(self._queue_count(inter, d))
            # phase & switching timer
            vec.append(1.0 if inter.current_phase == "NS_GREEN" else 0.0)
            vec.append(inter.switch_timer / 120.0 if inter.switching else 0.0)
            # ambulance flags (4 directions)
            for d in ("N", "S", "E", "W"):
                vec.append(self._ambulance_flag(inter, d))
        return np.array(vec, dtype=np.float32)

    # ── internal helpers ──────────────────────────────────────────────────────
    _DIR_VEC = {
        "N": (0,  1),   # approaching N face  → vehicle heading south
        "S": (0, -1),   # approaching S face  → vehicle heading north
        "E": (-1, 0),   # approaching E face  → vehicle heading west  (fixed)
        "W": (1,  0),   # approaching W face  → vehicle heading east  (fixed)
    }

    def _queue_count(self, inter, direction: str) -> float:
        """Normalised count of stopped vehicles approaching `inter` from `direction`."""
        pv = self._pygame
        move = pv.math.Vector2(self._DIR_VEC[direction])
        count = 0
        for v in self.sim.vehicles:
            if v.direction != move:
                continue
            to_int = pv.math.Vector2(inter.pos) - v.pos
            if to_int.length() < self.QUEUE_HORIZON and move.dot(to_int) > 0:
                if v.stopped or v.speed < 0.5:
                    count += 1
        return min(count / 8.0, 1.0)   # normalise; cap at 8 vehicles

    def _ambulance_flag(self, inter, direction: str) -> float:
        """1.0 if an ambulance is approaching `inter` from `direction`."""
        pv = self._pygame
        move = pv.math.Vector2(self._DIR_VEC[direction])
        for v in self.sim.vehicles:
            if not v.is_ambulance or v.direction != move:
                continue
            to_int = pv.math.Vector2(inter.pos) - v.pos
            if to_int.length() < self.AMB_HORIZON and move.dot(to_int) > 0:
                return 1.0
        return 0.0

    def _compute_reward(self, prev_wait: float) -> float:
        r = -self.sim.avg_wait_time * self.REWARD_SCALE

        # improvement bonus
        if self.sim.avg_wait_time < prev_wait:
            r += self.IMPROVE_BONUS

        # ambulance reward/penalty
        for v in self.sim.vehicles:
            if v.is_ambulance:
                if v.speed > v.max_speed * 0.4:
                    r += self.AMB_MOVING_BON          # moving freely  → reward
                else:
                    r -= self.AMB_WAITING_PEN         # stopped/slow   → penalty

        # game-over terminal penalty
        if self.sim.game_over:
            r -= self.GAMEOVER_PEN

        return r

