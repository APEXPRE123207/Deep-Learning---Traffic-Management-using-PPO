import os
import sys
import unittest
import numpy as np
os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
os.environ.setdefault('SDL_AUDIODRIVER', 'dummy')
os.environ.setdefault('TF_USE_LEGACY_KERAS', '1')
os.environ.setdefault('WRAPT_DISABLE_EXTENSIONS', 'true')

class TestSimulationIntegrity(unittest.TestCase):

    def test_simulation_manager_init(self):
        from simulation_manager import SimulationManager
        sim = SimulationManager()
        self.assertEqual(len(sim.road_network.intersections), 15, 'Expected 15 intersections in the road network')
        self.assertEqual(len(sim.vehicles), 0, 'Expected empty vehicle list at initialization')
        self.assertFalse(sim.game_over, 'Simulation should not initialize in game-over state')

    def test_simulation_step_and_vehicles(self):
        from simulation_manager import SimulationManager
        sim = SimulationManager()
        for _ in range(120):
            sim.update()
        self.assertGreaterEqual(sim.current_frame, 120)

    def test_intersection_manual_switch(self):
        from simulation_manager import SimulationManager
        sim = SimulationManager()
        inter = sim.road_network.intersections[1]
        self.assertGreater(len(inter.active_phases), 1, 'Intersection 1 should have multiple phases')
        initial_phase = inter.phase_index
        inter.switch_phase()
        self.assertNotEqual(inter.phase_index, initial_phase, 'Phase index should change on switch_phase()')

class TestObservationExtractor(unittest.TestCase):

    def test_observation_dimensions_and_types(self):
        from simulation_manager import SimulationManager
        from tf_traffic_env import TrafficObservationExtractor
        sim = SimulationManager()
        for _ in range(60):
            sim.update()
        obs = TrafficObservationExtractor.extract_observation(sim, 15)
        self.assertIsInstance(obs, np.ndarray, 'Observation must be a numpy ndarray')
        self.assertEqual(obs.shape, (180,), 'Observation vector must have shape (180,)')
        self.assertEqual(obs.dtype, np.float32, 'Observation dtype must be float32')
        self.assertTrue(np.all(np.isfinite(obs)), 'Observation vector must contain only finite numbers')
        self.assertTrue(np.all(obs >= 0.0), 'Observation features must be non-negative')
        self.assertTrue(np.all(obs <= 1.0), 'Observation features must be bounded within [0.0, 1.0]')

class TestFixedTimeController(unittest.TestCase):

    def test_fixed_time_actions(self):
        from evaluate_comparison import FixedTimeController
        ctrl = FixedTimeController(n_intersections=15)
        obs = np.zeros(180, dtype=np.float32)
        action = ctrl.get_action(obs)
        self.assertEqual(action.shape, (15,))
        self.assertTrue(np.all(action == 0), 'Fixed-time controller should maintain natural signal cycles (actions=0)')

class TestTFTrafficEnvAdapter(unittest.TestCase):

    def test_tf_environment_specs_and_steps(self):
        try:
            import tensorflow as tf
            import tf_agents
            from tf_traffic_env import TFTrafficEnv
        except ImportError:
            self.skipTest('TF-Agents / TensorFlow not yet installed in current environment.')
        env = TFTrafficEnv(headless=True, max_steps=10)
        obs_spec = env.observation_spec()
        act_spec = env.action_spec()
        self.assertEqual(obs_spec.shape, (180,))
        self.assertEqual(obs_spec.dtype, np.float32)
        self.assertEqual(len(act_spec), 15)
        self.assertEqual(act_spec[0].shape, ())
        self.assertEqual(act_spec[0].dtype, np.int32)
        self.assertEqual(act_spec[0].minimum, 0)
        self.assertEqual(act_spec[0].maximum, 1)
        time_step = env.reset()
        self.assertTrue(time_step.is_first())
        self.assertEqual(time_step.observation.shape, (180,))
        self.assertEqual(time_step.observation.dtype, np.float32)
        action = np.zeros(15, dtype=np.int32)
        next_step = env.step(action)
        self.assertFalse(next_step.is_first())
        self.assertTrue(np.isfinite(next_step.reward))
        self.assertEqual(next_step.observation.shape, (180,))
        metrics = env.get_episode_metrics()
        self.assertIn('total_reward', metrics)
        self.assertIn('mean_wait_s', metrics)
        self.assertIn('throughput_veh', metrics)
        self.assertIn('mean_queue_veh', metrics)

class TestTFAgentsPPOAgent(unittest.TestCase):

    def test_agent_initialization_and_sampling(self):
        try:
            import tensorflow as tf
            import tf_agents
            from tf_agents.environments import tf_py_environment
            from tf_traffic_env import TFTrafficEnv
            from tf_ppo_agent import TFTrafficPPOAgent
        except ImportError:
            self.skipTest('TF-Agents / TensorFlow not yet installed in current environment.')
        raw_env = TFTrafficEnv(headless=True, max_steps=5)
        tf_env = tf_py_environment.TFPyEnvironment(raw_env)
        agent_wrapper = TFTrafficPPOAgent(time_step_spec=tf_env.time_step_spec(), action_spec=tf_env.action_spec(), fc_layer_params=(64, 32), checkpoint_dir='models/tfagents/test_ckpt', policy_dir='models/tfagents/test_policy')
        time_step = tf_env.reset()
        action = agent_wrapper.select_action(time_step, greedy=False)
        self.assertEqual(action.shape, (15,))
        self.assertTrue(np.all((action == 0) | (action == 1)))
        greedy_act = agent_wrapper.select_action(time_step, greedy=True)
        self.assertEqual(greedy_act.shape, (15,))
        self.assertTrue(np.all((greedy_act == 0) | (greedy_act == 1)))
        ckpt_path = agent_wrapper.save_checkpoint()
        self.assertTrue(os.path.exists('models/tfagents/test_ckpt'))
        agent_wrapper.export_policy('models/tfagents/test_policy')
        self.assertTrue(os.path.exists('models/tfagents/test_policy/saved_model.pb'))
if __name__ == '__main__':
    unittest.main()
