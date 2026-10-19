import argparse
import os
import sys
import numpy as np
import pygame
from settings import SCREEN_WIDTH, SCREEN_HEIGHT, FPS, YELLOW, WHITE
from simulation_manager import SimulationManager
from tf_traffic_env import TrafficObservationExtractor
os.environ.setdefault('TF_USE_LEGACY_KERAS', '1')
os.environ.setdefault('WRAPT_DISABLE_EXTENSIONS', 'true')

def parse_args():
    p = argparse.ArgumentParser(description='Traffic Control Simulation with TF-Agents PPO')
    p.add_argument('--ai', action='store_true', help='Enable TF-Agents AI traffic light controller')
    p.add_argument('--greedy', action='store_true', help='Use deterministic policy')
    p.add_argument('--policy-dir', type=str, default='models/tfagents/policy', help='Path to exported TF-Agents SavedModel policy')
    p.add_argument('--checkpoint-dir', type=str, default='models/tfagents/checkpoints', help='Path to TF-Agents checkpoint directory (fallback if no SavedModel)')
    return p.parse_args()

class TFAgentsPolicyRunner:

    def __init__(self, policy_dir: str, checkpoint_dir: str, greedy: bool=True):
        self.greedy = greedy
        self.policy = None
        self.is_saved_model = False
        if os.path.exists(policy_dir) and os.path.exists(os.path.join(policy_dir, 'saved_model.pb')):
            try:
                import tensorflow as tf
                self.policy = tf.saved_model.load(policy_dir)
                self.is_saved_model = True
                print(f"[main] Loaded exported SavedModel policy from '{policy_dir}'")
                return
            except Exception as e:
                print(f'[main] Could not load SavedModel ({e}), trying checkpoint fallback...')
        try:
            from tf_traffic_env import TFTrafficEnv
            from tf_ppo_agent import TFTrafficPPOAgent
            from tf_agents.environments import tf_py_environment
            raw_env = TFTrafficEnv(headless=True)
            tf_env = tf_py_environment.TFPyEnvironment(raw_env)
            agent_wrapper = TFTrafficPPOAgent(time_step_spec=tf_env.time_step_spec(), action_spec=tf_env.action_spec(), checkpoint_dir=checkpoint_dir, policy_dir=policy_dir)
            restored = agent_wrapper.restore_checkpoint()
            if not restored:
                print(f"[main] Warning: No trained checkpoint found at '{checkpoint_dir}'. Running with initial weights.")
            self.policy = agent_wrapper.eval_policy if greedy else agent_wrapper.collect_policy
            self.is_saved_model = False
            print(f"[main] Loaded agent policy from checkpoint '{checkpoint_dir}'")
        except Exception as e:
            print(f'[main] Error initializing TF-Agents policy: {e}')
            raise

    def get_actions(self, obs: np.ndarray) -> np.ndarray:
        import tensorflow as tf
        from tf_agents.trajectories import time_step as ts
        obs_tensor = tf.convert_to_tensor(obs[np.newaxis, :], dtype=tf.float32)
        step_type = tf.constant([ts.StepType.MID], dtype=tf.int32)
        reward = tf.constant([0.0], dtype=tf.float32)
        discount = tf.constant([1.0], dtype=tf.float32)
        time_step = ts.TimeStep(step_type, reward, discount, obs_tensor)
        action_step = self.policy.action(time_step)
        action = action_step.action
        if isinstance(action, (tuple, list)):
            action_list = []
            for a in action:
                if hasattr(a, 'numpy'):
                    val = a.numpy()
                    action_list.append(int(val.item() if np.ndim(val) == 0 else val[0]))
                else:
                    action_list.append(int(a))
            action_arr = np.array(action_list, dtype=np.int32)
        elif hasattr(action, 'numpy'):
            action_arr = np.asarray(action.numpy(), dtype=np.int32).flatten()
        else:
            action_arr = np.asarray(action, dtype=np.int32).flatten()
        return action_arr

def main():
    args = parse_args()
    pygame.init()
    screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
    caption = 'Traffic Simulator - ' + ('AI Mode [TF-Agents PPO]' if args.ai else 'MANUAL Mode (Click to Switch)')
    pygame.display.set_caption(caption)
    clock = pygame.time.Clock()
    sim = SimulationManager()
    n_intersections = len(sim.road_network.intersections)
    runner = None
    if args.ai:
        runner = TFAgentsPolicyRunner(policy_dir=args.policy_dir, checkpoint_dir=args.checkpoint_dir, greedy=args.greedy)
    AI_ACT_INTERVAL = 30
    ai_timer = 0
    hud_font = pygame.font.SysFont('Arial', 18)
    info_font = pygame.font.SysFont('Arial', 14)
    paused = False
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_R or event.key == pygame.K_r:
                    sim = SimulationManager()
                    ai_timer = 0
            elif event.type == pygame.MOUSEBUTTONDOWN and (not args.ai):
                sim.handle_input(event)
        if paused:
            s = hud_font.render('PAUSED  (SPACE to resume)', True, YELLOW)
            screen.blit(s, (SCREEN_WIDTH // 2 - 110, SCREEN_HEIGHT // 2))
            pygame.display.flip()
            clock.tick(FPS)
            continue
        if runner and (not sim.game_over):
            ai_timer += 1
            if ai_timer >= AI_ACT_INTERVAL:
                ai_timer = 0
                obs = TrafficObservationExtractor.extract_observation(sim, n_intersections)
                actions = runner.get_actions(obs)
                for (i, act) in enumerate(actions):
                    if int(act) == 1:
                        inter = sim.road_network.intersections.get(i)
                        if inter and (not getattr(inter, 'switching', False)):
                            inter.switch_phase()
        sim.update()
        sim.draw(screen)
        mode_label = 'AI CONTROL [TF-Agents PPO]' if args.ai else 'MANUAL MODE (Click to Switch)'
        mode_color = (80, 220, 80) if args.ai else (220, 200, 80)
        screen.blit(hud_font.render(mode_label, True, mode_color), (10, 40))
        if args.ai:
            policy_type = 'Greedy (Argmax)' if args.greedy else 'Stochastic'
            screen.blit(info_font.render(f'Policy: {policy_type} | 15 Controlled Junctions', True, WHITE), (10, 62))
        screen.blit(info_font.render('SPACE=Pause  R=Reset  ESC=Quit', True, (160, 160, 160)), (10, SCREEN_HEIGHT - 22))
        pygame.display.flip()
        clock.tick(FPS)
    pygame.quit()
if __name__ == '__main__':
    main()
