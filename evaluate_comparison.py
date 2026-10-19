import argparse
import csv
import math
import os
import random
import sys
import time
import numpy as np
os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
os.environ.setdefault('SDL_AUDIODRIVER', 'dummy')
os.environ.setdefault('TF_USE_LEGACY_KERAS', '1')
os.environ.setdefault('WRAPT_DISABLE_EXTENSIONS', 'true')
from simulation_manager import SimulationManager
from tf_traffic_env import TrafficObservationExtractor

def parse_args():
    p = argparse.ArgumentParser(description='Evaluate and compare traffic controllers')
    p.add_argument('--episodes', type=int, default=5, help='Number of evaluation episodes per controller')
    p.add_argument('--steps-per-episode', type=int, default=500, help='Simulation steps per episode (default: 500)')
    p.add_argument('--seed', type=int, default=100, help='Base random seed for reproducible traffic sequences')
    p.add_argument('--tf-policy', type=str, default='models/tfagents/policy', help='Path to exported TF-Agents SavedModel policy')
    p.add_argument('--tf-checkpoint', type=str, default='models/tfagents/checkpoints', help='Path to TF-Agents checkpoint directory fallback')
    p.add_argument('--output-dir', type=str, default='evaluation', help='Directory to save logs, summary, and plots')
    p.add_argument('--no-plot', action='store_true', help='Skip plot generation')
    return p.parse_args()

class FixedTimeController:

    def __init__(self, cycle_steps: int=30, n_intersections: int=15):
        self.name = 'Fixed-Time Controller'
        self.cycle_steps = cycle_steps
        self.n_intersections = n_intersections
        self.step_count = 0

    def get_action(self, obs: np.ndarray) -> np.ndarray:
        self.step_count += 1
        if self.step_count % self.cycle_steps == 0:
            return np.ones(self.n_intersections, dtype=np.int32)
        return np.zeros(self.n_intersections, dtype=np.int32)

class TFAgentsPPOController:

    def __init__(self, policy_dir: str, checkpoint_dir: str, n_intersections: int=15):
        self.name = 'Proposed TF-Agents PPO'
        self.n_intersections = n_intersections
        self.runner = None
        try:
            from main import TFAgentsPolicyRunner
            self.runner = TFAgentsPolicyRunner(policy_dir, checkpoint_dir, greedy=True)
            print(f"[Eval] Loaded TF-Agents PPO policy from '{policy_dir}'")
        except Exception as e:
            print(f'[Eval] Note: TF-Agents policy not yet available ({e}).')

    def get_action(self, obs: np.ndarray) -> np.ndarray:
        if self.runner is None:
            return np.zeros(self.n_intersections, dtype=np.int32)
        return self.runner.get_actions(obs)

def run_evaluation_episode(controller, seed: int, max_steps: int=500, action_repeat: int=30) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    sim = SimulationManager()
    n_ints = len(sim.road_network.intersections)
    total_reward = 0.0
    wait_records = []
    queue_records = []
    ambulance_wait_records = []
    completed_vehicles = 0
    REWARD_SCALE = 0.05
    IMPROVE_BONUS = 0.3
    for step in range(max_steps):
        if sim.game_over:
            break
        obs = TrafficObservationExtractor.extract_observation(sim, n_ints)
        actions = controller.get_action(obs)
        for (i, act) in enumerate(actions):
            if int(act) == 1:
                inter = sim.road_network.intersections.get(i)
                if inter and (not getattr(inter, 'switching', False)):
                    inter.switch_phase()
        if len(sim.vehicles) > 0:
            prev_wait = sum((v.wait_frames for v in sim.vehicles)) / len(sim.vehicles) / 60.0
        else:
            prev_wait = 0.0
        for _ in range(action_repeat):
            sim.update()
            if sim.game_over:
                break
        completed_vehicles = sim.score
        n_veh = len(sim.vehicles)
        curr_wait = sum((v.wait_frames for v in sim.vehicles)) / n_veh / 60.0 if n_veh > 0 else 0.0
        wait_records.append(curr_wait)
        tot_q = sum((len(inter.vehicles_approaching(a_dir)) for inter in sim.road_network.intersections.values() for a_dir in inter.lanes_by_phase.get(inter.phase_index, [])))
        queue_records.append(tot_q)
        ambs = [v for v in sim.vehicles if getattr(v, 'is_ambulance', False)]
        amb_wait = sum((v.wait_frames for v in ambs)) / len(ambs) / 60.0 if ambs else 0.0
        ambulance_wait_records.append(amb_wait)
        step_reward = -curr_wait * REWARD_SCALE
        if curr_wait < prev_wait:
            step_reward += IMPROVE_BONUS
        step_reward -= amb_wait * 0.1
        if sim.game_over:
            step_reward -= 50.0
        total_reward += step_reward
    return {'controller': controller.name, 'seed': seed, 'steps_completed': step + 1, 'total_reward': total_reward, 'mean_wait_s': float(np.mean(wait_records)) if wait_records else 0.0, 'max_wait_s': float(np.max(wait_records)) if wait_records else 0.0, 'mean_queue_veh': float(np.mean(queue_records)) if queue_records else 0.0, 'throughput_veh': completed_vehicles, 'ambulance_wait_s': float(np.mean(ambulance_wait_records)) if ambulance_wait_records else 0.0, 'game_over': sim.game_over}

def generate_comparison_plots(summary_data: list, output_dir: str):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    controllers = [d['controller'] for d in summary_data]
    mean_waits = [d['mean_wait_s'] for d in summary_data]
    std_waits = [d['std_wait_s'] for d in summary_data]
    mean_thrs = [d['mean_throughput'] for d in summary_data]
    std_thrs = [d['std_throughput'] for d in summary_data]
    mean_rews = [d['mean_reward'] for d in summary_data]
    std_rews = [d['std_reward'] for d in summary_data]
    colors = ['#7f7f7f', '#2ca02c'][:len(controllers)]
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    (fig, ax) = plt.subplots(figsize=(7, 5))
    bars = ax.bar(controllers, mean_waits, yerr=std_waits, capsize=5, color=colors, alpha=0.85, width=0.45)
    ax.set_title('Average Vehicle Waiting Time (Lower is Better)', fontsize=13, fontweight='bold')
    ax.set_ylabel('Average Wait (seconds)')
    for b in bars:
        h = b.get_height()
        ax.annotate(f'{h:.1f}s', xy=(b.get_x() + b.get_width() / 2, h / 2), ha='center', va='center', color='white', fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'waiting_time_comparison.png'), dpi=200)
    plt.close()
    (fig, ax) = plt.subplots(figsize=(7, 5))
    bars = ax.bar(controllers, mean_thrs, yerr=std_thrs, capsize=5, color=colors, alpha=0.85, width=0.45)
    ax.set_title('Vehicle Throughput (Higher is Better)', fontsize=13, fontweight='bold')
    ax.set_ylabel('Vehicles Cleared per Episode')
    for b in bars:
        h = b.get_height()
        ax.annotate(f'{h:.0f}', xy=(b.get_x() + b.get_width() / 2, max(1, h / 2)), ha='center', va='center', color='white', fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'throughput_comparison.png'), dpi=200)
    plt.close()
    (fig, ax) = plt.subplots(figsize=(7, 5))
    bars = ax.bar(controllers, mean_rews, yerr=std_rews, capsize=5, color=colors, alpha=0.85, width=0.45)
    ax.set_title('Mean Episode Reward (Higher is Better)', fontsize=13, fontweight='bold')
    ax.set_ylabel('Total Reward')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'reward_comparison.png'), dpi=200)
    plt.close()
    (fig, (ax1, ax2, ax3)) = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle('Traffic Signal Controller Benchmark Comparison', fontsize=15, fontweight='bold')
    ax1.bar(controllers, mean_waits, yerr=std_waits, capsize=4, color=colors, alpha=0.8)
    ax1.set_title('Mean Wait Time (s)')
    ax1.set_ylabel('Seconds (Lower is Better)')
    ax2.bar(controllers, mean_thrs, yerr=std_thrs, capsize=4, color=colors, alpha=0.8)
    ax2.set_title('Throughput (Vehicles)')
    ax2.set_ylabel('Cleared Vehicles (Higher is Better)')
    ax3.bar(controllers, mean_rews, yerr=std_rews, capsize=4, color=colors, alpha=0.8)
    ax3.set_title('Episode Reward')
    ax3.set_ylabel('Reward (Higher is Better)')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'comprehensive_comparison.png'), dpi=200)
    plt.close()
    print(f"[Eval] Plots generated in '{output_dir}/'")

def write_markdown_report(summary_data: list, output_path: str):
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('# Traffic Signal System Benchmark Report\n\n')
        f.write('## Overview\n')
        f.write('This benchmark compares the baseline Fixed-Time controller against the proposed TF-Agents PPO Adaptive Controller.\n\n')
        f.write('## Performance Summary Table\n\n')
        f.write('| Controller | Mean Wait Time (s) | Throughput (Vehicles) | Mean Queue | Episode Reward |\n')
        f.write('| :--- | :---: | :---: | :---: | :---: |\n')
        for row in summary_data:
            f.write(f"| **{row['controller']}** | {row['mean_wait_s']:.2f} +/- {row['std_wait_s']:.2f} | {row['mean_throughput']:.1f} +/- {row['std_throughput']:.1f} | {row['mean_queue_veh']:.1f} | {row['mean_reward']:.2f} |\n")
        f.write('\n## Metric Graphs\n\n')
        f.write('- Waiting Time Comparison: `waiting_time_comparison.png`\n')
        f.write('- Vehicle Throughput: `throughput_comparison.png`\n')
        f.write('- Reward Curves: `reward_comparison.png`\n')
        f.write('- Full Benchmark Dashboard: `comprehensive_comparison.png`\n')
    print(f"[Eval] Markdown report written to '{output_path}'")

def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    print('\n' + '=' * 72)
    print('  Traffic Signal System  -  Comparative Evaluation')
    print(f'  Episodes per controller : {args.episodes}')
    print(f'  Steps per episode       : {args.steps_per_episode}')
    print(f'  Base Seed               : {args.seed}')
    print('=' * 72 + '\n')
    controllers = [FixedTimeController(), TFAgentsPPOController(args.tf_policy, args.tf_checkpoint)]
    detailed_records = []
    summary_data = []
    for ctrl in controllers:
        print(f'Evaluating {ctrl.name}...')
        (ctrl_waits, ctrl_thrs, ctrl_queues, ctrl_rews) = ([], [], [], [])
        for ep in range(1, args.episodes + 1):
            seed = args.seed + ep * 10
            metrics = run_evaluation_episode(ctrl, seed=seed, max_steps=args.steps_per_episode)
            metrics['episode'] = ep
            detailed_records.append(metrics)
            ctrl_waits.append(metrics['mean_wait_s'])
            ctrl_thrs.append(metrics['throughput_veh'])
            ctrl_queues.append(metrics['mean_queue_veh'])
            ctrl_rews.append(metrics['total_reward'])
            print(f"  Episode {ep}/{args.episodes} (Seed {seed}): Wait={metrics['mean_wait_s']:.2f}s | Throughput={metrics['throughput_veh']} | Reward={metrics['total_reward']:.2f}")
        summary_data.append({'controller': ctrl.name, 'mean_wait_s': float(np.mean(ctrl_waits)), 'std_wait_s': float(np.std(ctrl_waits)), 'mean_throughput': float(np.mean(ctrl_thrs)), 'std_throughput': float(np.std(ctrl_thrs)), 'mean_queue_veh': float(np.mean(ctrl_queues)), 'std_queue_veh': float(np.std(ctrl_queues)), 'mean_reward': float(np.mean(ctrl_rews)), 'std_reward': float(np.std(ctrl_rews))})
    detailed_path = os.path.join(args.output_dir, 'evaluation_metrics.csv')
    with open(detailed_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['controller', 'episode', 'seed', 'steps_completed', 'total_reward', 'mean_wait_s', 'max_wait_s', 'mean_queue_veh', 'throughput_veh', 'ambulance_wait_s', 'game_over'])
        writer.writeheader()
        writer.writerows(detailed_records)
    print(f'\n[Eval] Episode metrics written -> {detailed_path}')
    summary_path = os.path.join(args.output_dir, 'comparison_summary.csv')
    with open(summary_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['controller', 'mean_wait_s', 'std_wait_s', 'mean_throughput', 'std_throughput', 'mean_queue_veh', 'std_queue_veh', 'mean_reward', 'std_reward'])
        writer.writeheader()
        writer.writerows(summary_data)
    print(f'[Eval] Comparison summary written -> {summary_path}')
    write_markdown_report(summary_data, os.path.join(args.output_dir, 'evaluation_report.md'))
    if not args.no_plot:
        generate_comparison_plots(summary_data, args.output_dir)
    print('\n' + '=' * 72)
    print('  Evaluation Successfully Completed!')
    print('=' * 72 + '\n')
if __name__ == '__main__':
    main()
