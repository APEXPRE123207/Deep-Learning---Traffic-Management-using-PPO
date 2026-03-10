"""
train.py  –  PPO Training with Live Dashboard + Terminal Logs
=============================================================
Run:
    python train.py                   # train from scratch
    python train.py --resume          # continue from checkpoint
    python train.py --episodes 50     # quick test run
    python train.py --no-plot         # terminal only (fastest)
"""

import argparse
import csv
import os
import sys
import time
import threading
import queue

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int,   default=200)
    p.add_argument("--resume",   action="store_true")
    p.add_argument("--n-steps",  type=int,   default=512)
    p.add_argument("--lr",       type=float, default=3e-4)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--no-plot",  action="store_true",
                   help="Disable live dashboard (terminal logs only)")
    return p.parse_args()


RESET  = "\033[0m";  BOLD   = "\033[1m"
GREEN  = "\033[92m"; YELLOW = "\033[93m"
RED    = "\033[91m"; CYAN   = "\033[96m"
DIM    = "\033[2m"


def term_header(total_eps, obs_size, n_ints):
    print()
    print(f"{BOLD}{'═'*68}{RESET}")
    print(f"{BOLD}  PPO Traffic Simulator  –  Training{RESET}")
    print(f"{'═'*68}")
    print(f"  Episodes       : {CYAN}{total_eps}{RESET}  "
          f"(each = 2000 agent-steps × 30 sim-frames = 60k frames)")
    print(f"  Obs vector     : {CYAN}{obs_size}{RESET}  "
          f"(4 intersections × 10 features each)")
    print(f"  Actions/step   : {CYAN}{n_ints}{RESET}  "
          f"(1 binary keep/switch per intersection)")
    print(f"  Est. time/ep   : ~1–3 min on CPU")
    print(f"{'─'*68}")
    print(f"  {'Ep':>5}  {'Reward':>9}  {'AvgWait':>8}  "
          f"{'Veh':>4}  {'PG Loss':>9}  {'Val Loss':>9}  {'Time':>6}  Note")
    print(f"{'─'*68}")


def term_step_debug(ep, step, reward, avg_wait, n_veh, actions):
    act_str = " ".join(["SW" if a else "--" for a in actions])
    print(
        f"  {DIM}  ↳ ep{ep} step{step:>4} │ "
        f"r={reward:>6.2f} │ wait={avg_wait:>5.1f}s │ "
        f"veh={n_veh:>3} │ actions=[{act_str}]{RESET}"
    )
    sys.stdout.flush()


def term_update_debug(update_num, pg, vl, el):
    print(
        f"  {DIM}  ⚙  PPO update #{update_num:<4} │ "
        f"pg_loss={pg:.5f}  val_loss={vl:.5f}  entropy={el:.5f}{RESET}"
    )
    sys.stdout.flush()


def term_row(ep, total_eps, reward, avg_w, n_veh, pg, vl, ep_time, note=""):
    r_col = GREEN if reward > 0 else RED
    w_col = GREEN if avg_w < 50 else (YELLOW if avg_w < 150 else RED)
    print(
        f"  {ep:>5}  "
        f"{r_col}{reward:>9.2f}{RESET}  "
        f"{w_col}{avg_w:>8.2f}{RESET}  "
        f"{n_veh:>4}  "
        f"{DIM}{pg:>9.5f}  {vl:>9.5f}{RESET}  "
        f"{ep_time:>5.1f}s  {note}"
    )
    sys.stdout.flush()


def term_footer(best_reward, total_time):
    print(f"{'─'*68}")
    print(f"{BOLD}  Training complete!{RESET}")
    print(f"  Best reward  : {GREEN}{best_reward:.2f}{RESET}")
    print(f"  Total time   : {total_time/60:.1f} min")
    print(f"  Best model   : {CYAN}models/ppo_best.pth{RESET}")
    print(f"  Training log : {CYAN}models/train_log.csv{RESET}")
    print(f"{'═'*68}\n")


class LiveDashboard:
    """
    Receives data via a thread-safe Queue, redraws on each plt.pause() tick.
    Training runs in a background thread; matplotlib stays on the main thread.
    """
    SMOOTH = 10

    def __init__(self, total_episodes: int, data_queue: queue.Queue):
        import matplotlib
        matplotlib.use("TkAgg")
        import matplotlib.pyplot as plt
        import matplotlib.gridspec as gridspec
        self.plt  = plt
        self.q    = data_queue
        self.done = False
        self.total_episodes = total_episodes

        # data buffers
        self.ep=[]; self.rew=[]; self.wait=[]; self.veh=[]
        self.pg=[]; self.vl=[]; self.el=[]; self.wt=[]

        # build figure
        plt.style.use("dark_background")
        self.fig = plt.figure(figsize=(14, 9))
        self.fig.patch.set_facecolor("#0e0e0e")
        self.fig.suptitle("PPO Training Dashboard  –  Traffic Simulator",
                           fontsize=15, fontweight="bold", color="white", y=0.98)

        gs = gridspec.GridSpec(3, 3, figure=self.fig,
                               hspace=0.52, wspace=0.38,
                               left=0.07, right=0.97,
                               top=0.93, bottom=0.07)

        self.ax_r  = self.fig.add_subplot(gs[0, :2])
        self.ax_w  = self.fig.add_subplot(gs[1, :2])
        self.ax_v2 = self.fig.add_subplot(gs[2, :2])
        self.ax_pg = self.fig.add_subplot(gs[0, 2])
        self.ax_vl = self.fig.add_subplot(gs[1, 2])
        self.ax_t  = self.fig.add_subplot(gs[2, 2])

        self.status = self.fig.text(0.5, 0.005, "Waiting for first episode …",
                                    ha="center", fontsize=9, color="#888888")

        # Use matplotlib's animation timer – fires on main thread, no freezing
        self._timer = self.fig.canvas.new_timer(interval=500)
        self._timer.add_callback(self._tick)
        self._timer.start()

        plt.show(block=False)

    def _tick(self):
        updated = False
        # drain all pending data points from the queue
        while True:
            try:
                item = self.q.get_nowait()
                if item is None:        # sentinel → training finished
                    self.done = True
                    self._timer.stop()
                    self.plt.show(block=True)
                    return
                ep, rew, wait, veh, pg, vl, el, wt = item
                self.ep.append(ep);  self.rew.append(rew)
                self.wait.append(wait); self.veh.append(veh)
                self.pg.append(pg);  self.vl.append(vl)
                self.el.append(el);  self.wt.append(wt)
                updated = True
            except queue.Empty:
                break

        if updated and len(self.ep) > 0:
            self._redraw()

    def _smooth(self, d):
        w = self.SMOOTH
        return [np.mean(d[max(0,i-w+1):i+1]) for i in range(len(d))]

    def _style(self, ax, title, ylabel):
        ax.set_facecolor("#1a1a2e")
        ax.set_title(title, fontsize=9, color="#ccccff", pad=4)
        ax.set_ylabel(ylabel, fontsize=8, color="#aaaaaa")
        ax.set_xlabel("Episode", fontsize=8, color="#aaaaaa")
        ax.tick_params(colors="#888888", labelsize=7)
        for sp in ax.spines.values(): sp.set_edgecolor("#333355")
        ax.grid(True, color="#222244", linewidth=0.5, linestyle="--")

    C = dict(raw="#3a7ebf", sm="#f0a500", wait="#e05c5c", swait="#ff8c8c",
             veh="#5cb85c", pg="#bf7fbf", vl="#5bc8c8", t="#c8a45b")

    def _redraw(self):
        x = self.ep; C = self.C

        # reward
        self.ax_r.cla(); self._style(self.ax_r, "Episode Reward", "Reward")
        self.ax_r.plot(x, self.rew, color=C["raw"], alpha=0.3, lw=0.8)
        self.ax_r.plot(x, self._smooth(self.rew), color=C["sm"], lw=1.8,
                       label=f"Smooth ({self.SMOOTH}ep)")
        best_r  = max(self.rew)
        best_ep = x[self.rew.index(best_r)]
        self.ax_r.axhline(best_r, color="white", lw=0.6, ls=":", alpha=0.5)
        self.ax_r.text(x[-1], best_r, f"  best={best_r:.1f} (ep{best_ep})",
                       color="white", fontsize=7, va="bottom")
        self.ax_r.legend(fontsize=7, loc="lower right")

        # wait time
        self.ax_w.cla(); self._style(self.ax_w, "Average Wait Time", "Seconds")
        self.ax_w.plot(x, self.wait, color=C["wait"], alpha=0.3, lw=0.8)
        self.ax_w.plot(x, self._smooth(self.wait), color=C["swait"], lw=1.8)
        self.ax_w.axhline(200, color="#ff4444", lw=1.0, ls="--", alpha=0.7)
        self.ax_w.text(x[0], 202, "  game-over (200s)", color="#ff6666", fontsize=7)

        # vehicles
        self.ax_v2.cla(); self._style(self.ax_v2, "Vehicles on Map", "Count")
        self.ax_v2.fill_between(x, self.veh, alpha=0.25, color=C["veh"])
        self.ax_v2.plot(x, self.veh, color=C["veh"], lw=1.0)

        # pg loss
        self.ax_pg.cla(); self._style(self.ax_pg, "Policy Gradient Loss", "Loss")
        self.ax_pg.plot(x, self.pg, color=C["pg"], lw=0.8, alpha=0.5)
        self.ax_pg.plot(x, self._smooth(self.pg), color=C["pg"], lw=1.8)

        # value loss
        self.ax_vl.cla(); self._style(self.ax_vl, "Value Loss", "Loss")
        self.ax_vl.plot(x, self.vl, color=C["vl"], lw=0.8, alpha=0.5)
        self.ax_vl.plot(x, self._smooth(self.vl), color=C["vl"], lw=1.8)

        # time per episode
        self.ax_t.cla()
        avg_t  = np.mean(self.wt)
        remain = max(0, (self.total_episodes - x[-1]) * avg_t)
        eta    = f"{remain/60:.1f}min" if remain > 60 else f"{remain:.0f}s"
        self._style(self.ax_t, f"Time/Episode  (ETA≈{eta})", "Seconds")
        self.ax_t.bar(x, self.wt, color=C["t"], alpha=0.6, width=0.8)

        self.status.set_text(
            f"Ep {x[-1]}/{self.total_episodes}  │  "
            f"Reward: {self.rew[-1]:.1f}  │  "
            f"AvgWait: {self.wait[-1]:.2f}s  │  "
            f"Vehicles: {self.veh[-1]}  │  "
            f"{time.strftime('%H:%M:%S')}"
        )

        self.fig.canvas.draw_idle()


def run_training(args, data_queue):
    from traffic_env import TrafficEnv
    from ppo_agent   import PPOAgent

    env = TrafficEnv(headless=True)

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
        agent.load("models/ppo_best.pth")

    term_header(args.episodes, env.obs_size, env.n_intersections)

    log_file = open("models/train_log.csv", "w", newline="")
    log_csv  = csv.writer(log_file)
    log_csv.writerow(["episode","total_reward","avg_wait","n_vehicles",
                      "pg_loss","v_loss","ent_loss","wall_time_s"])

    best_reward  = -float("inf")
    update_count = 0
    t0_total     = time.time()

    start_ep = getattr(agent, 'current_episode', 0) + 1
    if start_ep > 1:
        print(f"  Resuming from episode {start_ep} (of {args.episodes})")

    for ep in range(start_ep, args.episodes + 1):
        obs       = env.reset()
        ep_reward = 0.0
        step      = 0
        last_m    = {}
        t0_ep     = time.time()

        while True:
            action, log_prob, value = agent.select_action(obs)
            next_obs, reward, done, info = env.step(action)

            agent.store(obs, action, reward, done, log_prob, value)
            ep_reward += reward
            obs        = next_obs
            step      += 1

            # debug line every 200 steps
            if step % 200 == 0:
                term_step_debug(ep, step, reward,
                                info["avg_wait"], info["n_vehicles"], action)

            if agent.buffer.is_full:
                last_m        = agent.update(obs)
                update_count += 1
                term_update_debug(update_count,
                                  last_m["pg_loss"],
                                  last_m["v_loss"],
                                  last_m["ent_loss"])

            if done:
                if agent.buffer._ptr > 0:
                    last_m        = agent.update(obs)
                    update_count += 1
                break

        ep_time = time.time() - t0_ep
        avg_w   = info["avg_wait"]
        pg      = last_m.get("pg_loss",  0.0)
        vl      = last_m.get("v_loss",   0.0)
        el      = last_m.get("ent_loss", 0.0)

        note = ""
        agent.current_episode = ep
        agent.save("models/ppo_latest.pth")
        if ep_reward > best_reward:
            best_reward = ep_reward
            agent.save("models/ppo_best.pth")
            note = f"{GREEN}★ new best{RESET}"
        if env.sim.game_over:
            note = f"{RED}✗ GAME OVER{RESET}"

        term_row(ep, args.episodes, ep_reward, avg_w,
                 info["n_vehicles"], pg, vl, ep_time, note)

        log_csv.writerow([ep, f"{ep_reward:.4f}", f"{avg_w:.4f}",
                          info["n_vehicles"], f"{pg:.6f}", f"{vl:.6f}",
                          f"{el:.6f}", f"{ep_time:.2f}"])
        log_file.flush()


        if data_queue is not None:
            data_queue.put((ep, ep_reward, avg_w,
                            info["n_vehicles"], pg, vl, el, ep_time))

    log_file.close()
    term_footer(best_reward, time.time() - t0_total)

    # signal dashboard that training is done
    if data_queue is not None:
        data_queue.put(None)


def main():
    args = parse_args()
    os.makedirs("models", exist_ok=True)

    if args.no_plot:
        # simple case: just run training on main thread
        run_training(args, data_queue=None)
        return

    # ── with dashboard: training on bg thread, matplotlib on main thread ──────
    data_queue = queue.Queue()

    train_thread = threading.Thread(
        target=run_training, args=(args, data_queue), daemon=True
    )

    try:
        dashboard = LiveDashboard(args.episodes, data_queue)
        train_thread.start()

        # matplotlib event loop stays here on the main thread
        while not dashboard.done:
            dashboard.plt.pause(0.5)

        train_thread.join(timeout=10)

    except Exception as e:
        print(f"\n{YELLOW}[dashboard] Failed to open: {e}{RESET}")
        print(f"{YELLOW}Falling back to terminal-only mode.{RESET}\n")
        run_training(args, data_queue=None)


if __name__ == "__main__":
    main()