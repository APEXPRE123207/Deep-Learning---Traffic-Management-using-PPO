"""
train.py  –  Headless PPO Training Script
==========================================
Run with:
    python train.py                   # train from scratch
    python train.py --resume          # continue from last checkpoint
    python train.py --episodes 300    # custom episode count

What it does
------------
  1. Initialises the traffic env in headless (no window) mode.
  2. Runs PPO rollouts: agent acts every ACTION_REPEAT frames.
  3. Saves the best model to  models/ppo_best.pth  after each episode
     that beats the previous best cumulative reward.
  4. Also saves a periodic checkpoint  models/ppo_latest.pth.
  5. Prints a live training log and saves  models/train_log.csv.

Usage tips
----------
  • Start with 100 episodes to check it runs, then 300-500 for good convergence.
  • Each episode ≈ 2000 agent steps × 30 sim-frames = 60 000 sim frames.
  • On a modern CPU this takes ~1-3 min per episode (no GPU needed).
"""

import argparse
import csv
import os
import sys
import time

# ── headless pygame must be set before any import that touches pygame ─────────
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np

from traffic_env import TrafficEnv
from ppo_agent   import PPOAgent


# ─────────────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="Train PPO on Traffic Simulator")
    p.add_argument("--episodes",  type=int,   default=200,
                   help="Total training episodes (default: 200)")
    p.add_argument("--resume",    action="store_true",
                   help="Resume training from models/ppo_latest.pth")
    p.add_argument("--n-steps",   type=int,   default=512,
                   help="Rollout length before each PPO update (default: 512)")
    p.add_argument("--lr",        type=float, default=3e-4,
                   help="Adam learning rate (default: 3e-4)")
    p.add_argument("--clip-eps",  type=float, default=0.2,
                   help="PPO clip epsilon (default: 0.2)")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
def train():
    args = parse_args()
    os.makedirs("models", exist_ok=True)

    # ── environment ──────────────────────────────────────────────────────────
    print("Initialising environment …")
    env = TrafficEnv(headless=True)
    print(f"  obs_size        = {env.obs_size}")
    print(f"  n_intersections = {env.n_intersections}")
    print(f"  action_repeat   = {env.ACTION_REPEAT} frames/step")
    print(f"  max_steps/ep    = {env.MAX_STEPS}")

    # ── agent ─────────────────────────────────────────────────────────────────
    agent = PPOAgent(
        obs_size        = env.obs_size,
        n_intersections = env.n_intersections,
        lr              = args.lr,
        n_steps         = args.n_steps,
        clip_eps        = args.clip_eps,
        n_epochs        = 6,
        batch_size      = 64,
        gamma           = 0.99,
        gae_lambda      = 0.95,
        entropy_coef    = 0.02,
        value_coef      = 0.5,
    )

    if args.resume and os.path.exists("models/ppo_latest.pth"):
        agent.load("models/ppo_latest.pth")
    elif os.path.exists("models/ppo_best.pth"):
        print("Found existing best model – continuing training from it.")
        agent.load("models/ppo_best.pth")

    # ── logging ───────────────────────────────────────────────────────────────
    log_path  = "models/train_log.csv"
    log_file  = open(log_path, "w", newline="")
    log_writer = csv.writer(log_file)
    log_writer.writerow([
        "episode", "total_reward", "avg_wait",
        "n_vehicles", "pg_loss", "v_loss", "ent_loss",
        "wall_time_s",
    ])

    best_reward = -float("inf")
    t0_total    = time.time()

    # ── training loop ─────────────────────────────────────────────────────────
    for ep in range(1, args.episodes + 1):
        obs          = env.reset()
        ep_reward    = 0.0
        step         = 0
        last_metrics = {}
        t0_ep        = time.time()

        while True:
            # ── collect one transition ────────────────────────────────────────
            action, log_prob, value = agent.select_action(obs)
            next_obs, reward, done, info = env.step(action)

            agent.store(obs, action, reward, done, log_prob, value)
            ep_reward += reward
            obs        = next_obs
            step      += 1

            # ── PPO update when buffer is full ────────────────────────────────
            if agent.buffer.is_full:
                last_metrics = agent.update(obs)
                agent.scheduler.step()

            if done:
                # flush any remaining transitions
                if agent.buffer._ptr > 0:
                    last_metrics = agent.update(obs)
                break

        # ── end of episode ────────────────────────────────────────────────────
        ep_time = time.time() - t0_ep
        avg_w   = info["avg_wait"]
        pg      = last_metrics.get("pg_loss",  0)
        vl      = last_metrics.get("v_loss",   0)
        el      = last_metrics.get("ent_loss", 0)

        print(
            f"Ep {ep:>4}/{args.episodes} │ "
            f"R={ep_reward:>8.2f} │ "
            f"AvgWait={avg_w:>6.2f}s │ "
            f"Veh={info['n_vehicles']:>3} │ "
            f"PG={pg:>6.4f} │ "
            f"V={vl:>6.4f} │ "
            f"{ep_time:.1f}s"
        )
        sys.stdout.flush()

        log_writer.writerow([
            ep, f"{ep_reward:.4f}", f"{avg_w:.4f}",
            info["n_vehicles"],
            f"{pg:.6f}", f"{vl:.6f}", f"{el:.6f}",
            f"{ep_time:.2f}",
        ])
        log_file.flush()

        # ── checkpointing ─────────────────────────────────────────────────────
        agent.save("models/ppo_latest.pth")
        if ep_reward > best_reward:
            best_reward = ep_reward
            agent.save("models/ppo_best.pth")
            print(f"  ★  New best reward: {best_reward:.2f}  → saved to models/ppo_best.pth")

    # ── done ──────────────────────────────────────────────────────────────────
    log_file.close()
    total_time = time.time() - t0_total
    print(f"\nTraining finished in {total_time/60:.1f} min.")
    print(f"Best episode reward : {best_reward:.2f}")
    print(f"Best model          : models/ppo_best.pth")
    print(f"Training log        : {log_path}")
    print("\nNow run:  python main.py --ai   to watch the agent play!")


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    train()
