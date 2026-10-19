import argparse
import csv
import os
import sys
import time
import numpy as np
import warnings
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
os.environ.setdefault('SDL_AUDIODRIVER', 'dummy')
os.environ.setdefault('TF_USE_LEGACY_KERAS', '1')
os.environ.setdefault('WRAPT_DISABLE_EXTENSIONS', 'true')
RESET = '\x1b[0m'
BOLD = '\x1b[1m'
GREEN = '\x1b[92m'
YELLOW = '\x1b[93m'
RED = '\x1b[91m'
CYAN = '\x1b[96m'
DIM = '\x1b[2m'

def parse_args():
    p = argparse.ArgumentParser(description='TF-Agents PPO Traffic Light Controller Training')
    p.add_argument('--episodes', type=int, default=100, help='Total number of episodes to train')
    p.add_argument('--resume', action='store_true', help='Resume training from existing checkpoint')
    p.add_argument('--n-steps', type=int, default=64, help='Rollout steps collected per PPO update')
    p.add_argument('--batch-size', type=int, default=64, help='Mini-batch size for PPO gradient updates')
    p.add_argument('--n-epochs', type=int, default=6, help='Optimization epochs per rollout update')
    p.add_argument('--lr', type=float, default=0.0003, help='Adam learning rate')
    p.add_argument('--clip-eps', type=float, default=0.2, help='PPO clipping epsilon')
    p.add_argument('--gamma', type=float, default=0.99, help='Discount factor')
    p.add_argument('--gae-lambda', type=float, default=0.95, help='GAE lambda')
    p.add_argument('--entropy-coef', type=float, default=0.02, help='Entropy bonus coefficient')
    p.add_argument('--value-coef', type=float, default=0.5, help='Value loss coefficient')
    p.add_argument('--max-steps-per-episode', type=int, default=300, help='Maximum agent steps per episode (default: 300)')
    p.add_argument('--seed', type=int, default=42, help='Random seed for environment and networks')
    p.add_argument('--checkpoint-dir', type=str, default='models/tfagents/checkpoints', help='Directory to save/load training checkpoints')
    p.add_argument('--policy-dir', type=str, default='models/tfagents/policy', help='Directory to export inference policy')
    p.add_argument('--eval-only', action='store_true', help='Skip training and run evaluation on exported policy')
    p.add_argument('--no-plot', action='store_true', help='Disable post-training plot generation')
    return p.parse_args()

def term_header(total_eps, n_intersections, obs_size, rollout_len):
    print()
    print(f"{BOLD}{'=' * 72}{RESET}")
    print(f'{BOLD}  TF-Agents PPO Traffic Signal System  -  Training Pipeline{RESET}')
    print(f"{'=' * 72}")
    print(f'  Episodes        : {CYAN}{total_eps}{RESET}')
    print(f'  Intersections   : {CYAN}{n_intersections}{RESET} (independent binary switching)')
    print(f'  Observation Dim : {CYAN}{obs_size}{RESET} (12 features x {n_intersections} intersections)')
    print(f'  Rollout Length  : {CYAN}{rollout_len}{RESET} steps per update')
    print(f"{'-' * 72}")
    print(f"  {'Ep':>5}  {'Reward':>9}  {'AvgWait':>8}  {'Queue':>6}  {'Throughput':>10}  {'Loss':>8}  {'Time':>6}  Note")
    print(f"{'-' * 72}")

def term_row(ep, reward, avg_wait, queue_len, throughput, loss, ep_time, note=''):
    r_col = GREEN if reward > 0 else RED
    w_col = GREEN if avg_wait < 50 else YELLOW if avg_wait < 150 else RED
    loss_str = f'{loss:.4f}' if loss is not None else '---'
    print(f'  {ep:>5}  {r_col}{reward:>9.2f}{RESET}  {w_col}{avg_wait:>8.2f}s{RESET} {queue_len:>6.1f}  {throughput:>10}  {DIM}{loss_str:>8}{RESET}  {ep_time:>5.1f}s  {note}')
    sys.stdout.flush()

def generate_plots(csv_path: str, output_path: str):
    if not os.path.exists(csv_path):
        return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    (episodes, rewards, waits, queues, throughputs, losses) = ([], [], [], [], [], [])
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            episodes.append(int(row['episode']))
            rewards.append(float(row['total_reward']))
            waits.append(float(row['avg_wait_s']))
            queues.append(float(row['mean_queue_veh']))
            throughputs.append(int(row['throughput_veh']))
            losses.append(float(row['train_loss']) if row['train_loss'] != '---' else 0.0)
    if not episodes:
        return
    plt.style.use('seaborn-v0_8-darkgrid' if 'seaborn-v0_8-darkgrid' in plt.style.available else 'default')
    (fig, axes) = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('TF-Agents PPO Traffic Control - Training Metrics', fontsize=15, fontweight='bold')
    axes[0, 0].plot(episodes, rewards, color='#1f77b4', alpha=0.4, label='Raw')
    window = min(10, len(rewards))
    if window > 1:
        smoothed = np.convolve(rewards, np.ones(window) / window, mode='valid')
        axes[0, 0].plot(episodes[window - 1:], smoothed, color='#1f77b4', lw=2, label=f'Moving Avg ({window})')
    axes[0, 0].set_title('Total Episode Reward')
    axes[0, 0].set_xlabel('Episode')
    axes[0, 0].set_ylabel('Reward')
    axes[0, 0].legend()
    axes[0, 1].plot(episodes, waits, color='#d62728', alpha=0.4, label='Raw')
    if window > 1:
        smoothed_w = np.convolve(waits, np.ones(window) / window, mode='valid')
        axes[0, 1].plot(episodes[window - 1:], smoothed_w, color='#d62728', lw=2, label=f'Moving Avg ({window})')
    axes[0, 1].set_title('Average Vehicle Wait Time (s)')
    axes[0, 1].set_xlabel('Episode')
    axes[0, 1].set_ylabel('Seconds')
    axes[0, 1].legend()
    axes[1, 0].bar(episodes, throughputs, color='#2ca02c', alpha=0.6)
    axes[1, 0].set_title('Completed Vehicles (Throughput)')
    axes[1, 0].set_xlabel('Episode')
    axes[1, 0].set_ylabel('Vehicles Cleared')
    axes[1, 1].plot(episodes, losses, color='#9467bd', lw=1.5)
    axes[1, 1].set_title('PPO Total Loss')
    axes[1, 1].set_xlabel('Episode')
    axes[1, 1].set_ylabel('Loss')
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close()
    print(f'  Plots generated -> {output_path}')

def evaluate_policy(agent_wrapper, tf_env, eval_episodes: int=5):
    print(f'\n{BOLD}Running Evaluation ({eval_episodes} episodes)...{RESET}')
    (eval_rewards, eval_waits, eval_throughputs) = ([], [], [])
    for ep in range(1, eval_episodes + 1):
        time_step = tf_env.reset()
        ep_reward = 0.0
        while not time_step.is_last():
            action = agent_wrapper.select_action(time_step, greedy=True)
            time_step = tf_env.step(action)
            ep_reward += float(time_step.reward.numpy()[0])
        metrics = tf_env.pyenv.envs[0].get_episode_metrics()
        eval_rewards.append(ep_reward)
        eval_waits.append(metrics['mean_wait_s'])
        eval_throughputs.append(metrics['throughput_veh'])
        print(f"  Eval Ep {ep}: Reward={ep_reward:.2f}, Mean Wait={metrics['mean_wait_s']:.2f}s, Throughput={metrics['throughput_veh']}")
    print(f'{BOLD}Evaluation Summary:{RESET}')
    print(f'  Mean Reward    : {np.mean(eval_rewards):.2f} +/- {np.std(eval_rewards):.2f}')
    print(f'  Mean Wait Time : {np.mean(eval_waits):.2f}s +/- {np.std(eval_waits):.2f}s')
    print(f'  Mean Throughput: {np.mean(eval_throughputs):.1f} +/- {np.std(eval_throughputs):.1f} vehicles')

def main():
    args = parse_args()
    os.makedirs('models/tfagents/checkpoints', exist_ok=True)
    os.makedirs('models/tfagents/policy', exist_ok=True)
    os.makedirs('models/tfagents/evaluation', exist_ok=True)
    import random
    random.seed(args.seed)
    np.random.seed(args.seed)
    try:
        import tensorflow as tf
        from tf_agents.environments import tf_py_environment
        from tf_agents.replay_buffers import tf_uniform_replay_buffer
        from tf_agents.drivers import dynamic_step_driver
        from tf_agents.utils import common
        from tf_traffic_env import TFTrafficEnv
        from tf_ppo_agent import TFTrafficPPOAgent
    except ImportError as e:
        print(f'\n{RED}[Error] Could not import TF-Agents or TensorFlow: {e}{RESET}')
        print('Please activate your conda environment with TF-Agents installed:')
        print('    conda env create -f environment.yml')
        print('    conda activate tfagents-traffic\n')
        sys.exit(1)
    tf.random.set_seed(args.seed)
    raw_env = TFTrafficEnv(headless=True, max_steps=args.max_steps_per_episode, seed=args.seed)
    tf_env = tf_py_environment.TFPyEnvironment(raw_env)
    agent_wrapper = TFTrafficPPOAgent(time_step_spec=tf_env.time_step_spec(), action_spec=tf_env.action_spec(), learning_rate=args.lr, gamma=args.gamma, gae_lambda=args.gae_lambda, clip_eps=args.clip_eps, entropy_coef=args.entropy_coef, value_coef=args.value_coef, n_epochs=args.n_epochs, checkpoint_dir=args.checkpoint_dir, policy_dir=args.policy_dir)
    if args.resume:
        agent_wrapper.restore_checkpoint()
    if args.eval_only:
        evaluate_policy(agent_wrapper, tf_env, eval_episodes=5)
        return
    replay_buffer = tf_uniform_replay_buffer.TFUniformReplayBuffer(data_spec=agent_wrapper.agent.collect_data_spec, batch_size=tf_env.batch_size, max_length=args.n_steps + 50)
    collect_driver = dynamic_step_driver.DynamicStepDriver(env=tf_env, policy=agent_wrapper.collect_policy, observers=[replay_buffer.add_batch], num_steps=args.n_steps)
    train_step = common.function(agent_wrapper.agent.train)
    term_header(args.episodes, raw_env.n_intersections, raw_env.obs_size, args.n_steps)
    log_path = 'models/tfagents/train_log.csv'
    start_ep = 1
    best_reward = -float('inf')
    if args.resume and os.path.exists(log_path):
        try:
            with open(log_path, 'r') as f:
                rows = list(csv.DictReader(f))
                if rows:
                    start_ep = int(rows[-1]['episode']) + 1
                    best_reward = max(float(r['total_reward']) for r in rows)
        except Exception:
            pass

    file_mode = 'a' if args.resume and os.path.exists(log_path) else 'w'
    log_file = open(log_path, file_mode, newline='')
    log_csv = csv.writer(log_file)
    if file_mode == 'w':
        log_csv.writerow(['episode', 'total_reward', 'avg_wait_s', 'mean_queue_veh', 'throughput_veh', 'ambulance_wait_s', 'train_loss', 'ep_time_s'])

    t0_all = time.time()
    try:
        for ep in range(start_ep, start_ep + args.episodes):
            t0_ep = time.time()
            time_step = tf_env.reset()
            ep_reward = 0.0
            step_in_ep = 0
            latest_loss = None
            while step_in_ep < args.max_steps_per_episode:
                (time_step, _) = collect_driver.run(time_step=time_step)
                trajectories = replay_buffer.gather_all()
                loss_info = train_step(trajectories)
                replay_buffer.clear()
                if loss_info is not None and hasattr(loss_info, 'loss'):
                    latest_loss = float(loss_info.loss.numpy())
                step_in_ep += args.n_steps
                loss_str = f'{latest_loss:.4f}' if latest_loss is not None else '---'
                sys.stdout.write(f'\r  -> Ep {ep:>3} | Step {step_in_ep:>4}/{args.max_steps_per_episode} | Loss: {loss_str} ')
                sys.stdout.flush()
                if raw_env.sim.game_over:
                    break
            sys.stdout.write('\r' + ' ' * 60 + '\r')
            ep_time = time.time() - t0_ep
            metrics = raw_env.get_episode_metrics()
            ep_reward = metrics['total_reward']
            avg_wait = metrics['mean_wait_s']
            mean_queue = metrics['mean_queue_veh']
            throughput = metrics['throughput_veh']
            note = ''
            agent_wrapper.save_checkpoint()
            if ep_reward > best_reward:
                best_reward = ep_reward
                agent_wrapper.export_policy()
                note = f'{GREEN}* best{RESET}'
            if metrics['game_over']:
                note = f'{RED}[GAME OVER]{RESET}'
            term_row(ep, ep_reward, avg_wait, mean_queue, throughput, latest_loss, ep_time, note)
            loss_cell = f'{latest_loss:.6f}' if latest_loss is not None else '---'
            log_csv.writerow([ep, f'{ep_reward:.4f}', f'{avg_wait:.4f}', f'{mean_queue:.2f}', throughput, f"{metrics['ambulance_wait_s']:.2f}", loss_cell, f'{ep_time:.2f}'])
            log_file.flush()
    except KeyboardInterrupt:
        print(f'\n{YELLOW}[Training Interrupted by User]{RESET}')
        agent_wrapper.save_checkpoint()
        agent_wrapper.export_policy()
        print(f'{GREEN}Successfully saved latest checkpoint and exported policy!{RESET}')
    finally:
        log_file.close()
    total_duration = time.time() - t0_all
    print(f"{'-' * 72}")
    print(f'{BOLD}  Training Session Ended{RESET}')
    print(f'  Best Cumulative Reward : {GREEN}{best_reward:.2f}{RESET}')
    print(f'  Total Duration         : {total_duration / 60:.2f} min')
    print(f'  Checkpoints Directory  : {CYAN}{args.checkpoint_dir}{RESET}')
    print(f'  Exported Policy        : {CYAN}{args.policy_dir}{RESET}')
    print(f'  Training Log CSV       : {CYAN}{log_path}{RESET}')
    print(f"{'=' * 72}\n")
    if not args.no_plot:
        generate_plots(log_path, 'models/tfagents/evaluation/training_curves.png')
if __name__ == '__main__':
    main()
