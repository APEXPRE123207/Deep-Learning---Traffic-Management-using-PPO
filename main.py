"""
main.py  –  Traffic Control Simulator  (Phase 2 – PPO)
=======================================================
Usage
-----
    python main.py            # manual control  (click intersections)
    python main.py --ai       # PPO agent controls the lights
    python main.py --ai --greedy   # deterministic (argmax) policy

Controls
--------
    Mouse click    : (manual mode) toggle phase at nearest intersection
    ESC / Q        : quit
    SPACE          : pause / resume
    R              : reset simulation
"""

import argparse
import os
import sys
import pygame

from settings           import *
from simulation_manager import SimulationManager


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ai",     action="store_true",
                   help="Use trained PPO agent (loads models/ppo_best.pth)")
    p.add_argument("--greedy", action="store_true",
                   help="Use greedy (argmax) policy instead of sampling")
    p.add_argument("--model",  type=str, default="models/ppo_best.pth",
                   help="Path to model checkpoint")
    return p.parse_args()


def load_agent(args, sim):
    """Load PPO agent and attach the env observation helper."""
    try:
        from traffic_env import TrafficEnv
        from ppo_agent   import PPOAgent

        # Lightweight env used only for get_observation()
        env                 = object.__new__(TrafficEnv)
        env._pygame         = pygame
        env.sim             = sim
        env.n_intersections = len(sim.road_network.intersections)
        env.obs_size        = env.n_intersections * 10
        env.QUEUE_HORIZON   = TrafficEnv.QUEUE_HORIZON
        env.AMB_HORIZON     = TrafficEnv.AMB_HORIZON

        agent = PPOAgent(env.obs_size, env.n_intersections)
        agent.load(args.model, inference_only=True)
        print(f"[main] PPO agent loaded from {args.model}")
        return agent, env

    except FileNotFoundError:
        print(f"[main] Model not found at {args.model}.")
        print("       Run  python train.py  first, then relaunch with --ai.")
        sys.exit(1)
    except Exception as exc:
        print(f"[main] Could not load agent: {exc}")
        raise


def main():
    args = parse_args()

    pygame.init()
    screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
    pygame.display.set_caption(
        "Traffic Simulator – Phase 2 PPO"
        + ("  [AI]" if args.ai else "  [MANUAL]")
    )
    clock = pygame.time.Clock()
    sim   = SimulationManager()

    agent, env_helper = None, None
    if args.ai:
        agent, env_helper = load_agent(args, sim)

    from traffic_env import TrafficEnv
    AI_ACT_INTERVAL = TrafficEnv.ACTION_REPEAT
    ai_timer        = 0

    hud_font  = pygame.font.SysFont("Arial", 18)
    info_font = pygame.font.SysFont("Arial", 14)
    paused    = False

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
                elif event.key == pygame.K_r:
                    sim = SimulationManager()
                    if env_helper:
                        env_helper.sim = sim
                    ai_timer = 0
            elif event.type == pygame.MOUSEBUTTONDOWN and not args.ai:
                sim.handle_input(event)

        if paused:
            s = hud_font.render("PAUSED  (SPACE to resume)", True, YELLOW)
            screen.blit(s, (SCREEN_WIDTH // 2 - 110, SCREEN_HEIGHT // 2))
            pygame.display.flip()
            clock.tick(FPS)
            continue

        # AI acts every ACTION_REPEAT frames
        if agent and not sim.game_over:
            ai_timer += 1
            if ai_timer >= AI_ACT_INTERVAL:
                ai_timer = 0
                obs = env_helper.get_observation()
                actions = (agent.get_greedy_action(obs) if args.greedy
                           else agent.select_action(obs)[0])
                for i, act in enumerate(actions):
                    if int(act) == 1:
                        inter = sim.road_network.intersections[i]
                        if not inter.switching:
                            inter.switch_phase()

        sim.update()
        sim.draw(screen)

        # HUD
        mode_label = "AI CONTROL  [PPO]" if args.ai else "MANUAL  (click to switch)"
        mode_color = (80, 220, 80)       if args.ai else (220, 200, 80)
        screen.blit(hud_font.render(mode_label, True, mode_color), (10, 40))
        if args.ai:
            screen.blit(info_font.render(
                f"Model updates: {agent.total_updates}", True, WHITE
            ), (10, 62))
        screen.blit(info_font.render(
            "SPACE=pause  R=reset  ESC=quit", True, (150, 150, 150)
        ), (10, SCREEN_HEIGHT - 22))

        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()


if __name__ == "__main__":
    main()
