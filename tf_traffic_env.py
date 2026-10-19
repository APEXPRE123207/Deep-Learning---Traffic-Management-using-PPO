import os
import math
import numpy as np

def enable_headless():
    os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
    os.environ.setdefault('SDL_AUDIODRIVER', 'dummy')
try:
    import tensorflow as tf
    from tf_agents.environments import py_environment
    from tf_agents.specs import array_spec
    from tf_agents.trajectories import time_step as ts
    TF_AGENTS_AVAILABLE = True
except ImportError:
    TF_AGENTS_AVAILABLE = False

    class py_environment:

        class PyEnvironment:
            pass

class TrafficObservationExtractor:
    QUEUE_HORIZON = 250
    AMB_HORIZON = 400

    @staticmethod
    def extract_observation(sim_manager, n_intersections: int=15) -> np.ndarray:
        from settings import GREEN_DURATION
        vec = []
        v_map = {i: [] for i in range(n_intersections)}
        for v in sim_manager.vehicles:
            if v.active and v.current_edge_idx < len(v.route) - 1:
                target_node = v.route[v.current_edge_idx + 1]
                if target_node in v_map:
                    v_map[target_node].append(v)
        for i in range(n_intersections):
            inter = sim_manager.road_network.intersections.get(i)
            if not inter:
                vec.extend([0.0] * 12)
                continue
            queues = {'NORTH': 0, 'EAST': 0, 'SOUTH': 0, 'WEST': 0}
            ambs = {'NORTH': 0.0, 'EAST': 0.0, 'SOUTH': 0.0, 'WEST': 0.0}
            for v in v_map[i]:
                prev_node_id = v.route[v.current_edge_idx]
                prev_node = sim_manager.road_network.intersections.get(prev_node_id)
                if not prev_node:
                    continue
                angle = math.degrees(math.atan2(prev_node.y - inter.y, prev_node.x - inter.x))
                if -45 <= angle < 45:
                    app = 'EAST'
                elif 45 <= angle < 135:
                    app = 'SOUTH'
                elif 135 <= angle <= 180 or -180 <= angle < -135:
                    app = 'WEST'
                else:
                    app = 'NORTH'
                dist_to_center = math.hypot(inter.x - v.pos[0], inter.y - v.pos[1])
                if dist_to_center < TrafficObservationExtractor.QUEUE_HORIZON and v.speed < 0.5:
                    queues[app] += 1
                if v.is_ambulance and dist_to_center < TrafficObservationExtractor.AMB_HORIZON:
                    ambs[app] = 1.0
            q_N = min(queues['NORTH'] / 10.0, 1.0)
            q_E = min(queues['EAST'] / 10.0, 1.0)
            q_S = min(queues['SOUTH'] / 10.0, 1.0)
            q_W = min(queues['WEST'] / 10.0, 1.0)
            g_N = 1.0 if inter.signals.get('NORTH') == 'GREEN' else 0.0
            g_E = 1.0 if inter.signals.get('EAST') == 'GREEN' else 0.0
            g_S = 1.0 if inter.signals.get('SOUTH') == 'GREEN' else 0.0
            g_W = 1.0 if inter.signals.get('WEST') == 'GREEN' else 0.0
            progress = min(inter.phase_timer / max(1, GREEN_DURATION), 1.0)
            amb_S_W = max(ambs['SOUTH'], ambs['WEST'])
            vec.extend([q_N, q_E, q_S, q_W, g_N, g_E, g_S, g_W, progress, ambs['NORTH'], ambs['EAST'], amb_S_W])
        return np.array(vec, dtype=np.float32)

class TFTrafficEnv(py_environment.PyEnvironment):
    ACTION_REPEAT = 30
    MAX_STEPS = 2000
    QUEUE_HORIZON = 250
    AMB_HORIZON = 400
    REWARD_SCALE = 0.05
    IMPROVE_BONUS = 0.3
    GAMEOVER_PEN = 150.0

    def __init__(self, headless: bool=True, max_steps: int=2000, action_repeat: int=30, seed: int=None):
        if not TF_AGENTS_AVAILABLE:
            raise ImportError('TF-Agents is not installed. Please activate your conda environment with tf-agents (see environment.yml).')
        super().__init__()
        self.headless = headless
        self.max_steps = max_steps
        self.action_repeat = action_repeat
        self.seed_val = seed
        if headless:
            enable_headless()
        import pygame
        self._pygame = pygame
        pygame.init()
        if headless:
            self._screen = pygame.Surface((1100, 1100))
        else:
            self._screen = pygame.display.set_mode((1200, 900))
        self._build_sim()
        self._observation_spec = array_spec.BoundedArraySpec(shape=(self.obs_size,), dtype=np.float32, minimum=0.0, maximum=1.0, name='observation')
        self._action_spec = tuple((array_spec.BoundedArraySpec(shape=(), dtype=np.int32, minimum=0, maximum=1, name=f'action_{i}') for i in range(self.n_intersections)))
        self._episode_ended = False

    def _build_sim(self):
        from simulation_manager import SimulationManager
        if self.seed_val is not None:
            import random
            random.seed(self.seed_val)
            np.random.seed(self.seed_val)
        self.sim = SimulationManager()
        self.n_intersections = len(self.sim.road_network.intersections)
        self.obs_size = self.n_intersections * 12
        self.action_size = self.n_intersections
        self._step_count = 0
        self.episode_reward = 0.0
        self.wait_history = []
        self.queue_history = []
        self.completed_vehicles = 0
        self.total_spawned_vehicles = 0
        self.ambulance_waits = []

    def action_spec(self):
        return self._action_spec

    def observation_spec(self):
        return self._observation_spec

    def _reset(self):
        self._episode_ended = False
        self._build_sim()
        obs = self.get_observation()
        return ts.restart(obs)

    def _step(self, action):
        if self._episode_ended:
            return self.reset()
        if isinstance(action, (tuple, list)):
            action_list = []
            for a in action:
                if hasattr(a, 'numpy'):
                    val = a.numpy()
                    action_list.append(int(val.item() if np.ndim(val) == 0 else val[0]))
                else:
                    action_list.append(int(a))
            action = np.array(action_list, dtype=np.int32)
        else:
            if hasattr(action, 'numpy'):
                action = action.numpy()
            action = np.asarray(action, dtype=np.int32).flatten()
        for (i, act) in enumerate(action):
            if int(act) == 1:
                inter = self.sim.road_network.intersections.get(i)
                if inter and (not getattr(inter, 'switching', False)):
                    inter.switch_phase()
        if len(self.sim.vehicles) > 0:
            prev_wait = sum((v.wait_frames for v in self.sim.vehicles)) / len(self.sim.vehicles) / 60.0
        else:
            prev_wait = 0.0
        prev_vehicle_ids = {id(v) for v in self.sim.vehicles}
        for _ in range(self.action_repeat):
            self.sim.update()
            if not self.headless:
                self.sim.draw(self._screen)
                self._pygame.event.pump()
                self._pygame.display.flip()
                self.sim.clock.tick(60)
        self._step_count += 1
        current_vehicle_ids = {id(v) for v in self.sim.vehicles}
        despawned_count = len(prev_vehicle_ids - current_vehicle_ids)
        self.completed_vehicles += despawned_count
        if len(self.sim.vehicles) > 0:
            current_wait = sum((v.wait_frames for v in self.sim.vehicles)) / len(self.sim.vehicles) / 60.0
            amb_waits = [v.wait_frames / 60.0 for v in self.sim.vehicles if v.is_ambulance]
            if amb_waits:
                self.ambulance_waits.extend(amb_waits)
        else:
            current_wait = 0.0
        stopped_vehicles = sum((1 for v in self.sim.vehicles if v.speed < 0.5))
        self.queue_history.append(stopped_vehicles)
        self.wait_history.append(current_wait)
        reward = float(self._compute_reward(prev_wait, current_wait))
        self.episode_reward += reward
        is_game_over = bool(self.sim.game_over)
        is_timeout = bool(self._step_count >= self.max_steps)
        obs = self.get_observation()
        if is_game_over:
            self._episode_ended = True
            reward -= float(self.GAMEOVER_PEN)
            self.episode_reward -= float(self.GAMEOVER_PEN)
            return ts.termination(obs, reward=np.float32(reward))
        elif is_timeout:
            self._episode_ended = True
            return ts.termination(obs, reward=np.float32(reward))
        else:
            return ts.transition(obs, reward=np.float32(reward), discount=np.float32(0.99))

    def get_observation(self) -> np.ndarray:
        return TrafficObservationExtractor.extract_observation(self.sim, self.n_intersections)

    def _compute_reward(self, prev_wait: float, current_wait: float) -> float:
        r = -current_wait * self.REWARD_SCALE
        if current_wait < prev_wait:
            r += self.IMPROVE_BONUS
        return r

    def get_episode_metrics(self) -> dict:
        avg_wait = float(np.mean(self.wait_history)) if self.wait_history else 0.0
        avg_queue = float(np.mean(self.queue_history)) if self.queue_history else 0.0
        amb_wait = float(np.mean(self.ambulance_waits)) if self.ambulance_waits else 0.0
        return {'total_reward': float(self.episode_reward), 'mean_wait_s': avg_wait, 'mean_queue_veh': avg_queue, 'throughput_veh': int(self.completed_vehicles), 'active_vehicles': int(len(self.sim.vehicles)), 'ambulance_wait_s': amb_wait, 'steps': int(self._step_count), 'game_over': bool(self.sim.game_over)}
