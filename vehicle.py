import pygame
import math
import random
from settings import *


class Vehicle(pygame.sprite.Sprite):
    """
    Top-down vehicle sprite with proper car graphics.
    Vehicles have randomised colours; ambulances are white with a red cross.
    """

    # Surface cache: key = (is_ambulance, color_index) → pre-rotated surfaces dict
    _surf_cache: dict = {}

    def __init__(self, x, y, direction, is_ambulance=False):
        super().__init__()

        self.is_ambulance = is_ambulance
        self.color        = (COLOR_AMBULANCE if is_ambulance
                             else random.choice(CAR_COLORS))

        # Build base surface (facing UP = north)
        base = self._build_surface()

        # Rotate to match direction
        angle = math.degrees(math.atan2(-direction[1], direction[0])) - 90
        self.image = pygame.transform.rotate(base, angle)
        self.rect  = self.image.get_rect()

        self.pos       = pygame.math.Vector2(x, y)
        self.direction = (pygame.math.Vector2(direction).normalize()
                         if direction != (0, 0)
                         else pygame.math.Vector2(1, 0))
        self.rect.center = (x, y)

        self.speed      = 0.0
        self.max_speed  = SPEED_AMBULANCE if is_ambulance else SPEED_STANDARD
        self.waiting_time = 0.0
        self.stopped    = False

        # Siren flash for ambulance
        self._siren_tick = 0

    # ── surface builder ───────────────────────────────────────────────────────
    def _build_surface(self) -> pygame.Surface:
        W, H = 14, 24
        surf = pygame.Surface((W, H), pygame.SRCALPHA)

        if self.is_ambulance:
            self._draw_ambulance(surf, W, H)
        else:
            self._draw_car(surf, W, H)

        return surf

    def _draw_car(self, surf, W, H):
        c = self.color
        # shadow / outline
        pygame.draw.rect(surf, (0, 0, 0, 80), (1, 1, W-2, H-2), border_radius=4)
        # body
        pygame.draw.rect(surf, c, (0, 0, W, H), border_radius=4)
        # darker roof panel
        roof_c = tuple(max(0, v - 40) for v in c)
        pygame.draw.rect(surf, roof_c, (2, 6, W-4, H-12), border_radius=2)
        # windshield (top)
        pygame.draw.rect(surf, (180, 220, 255, 180), (2, 3, W-4, 5), border_radius=2)
        # rear window
        pygame.draw.rect(surf, (140, 180, 220, 140), (2, H-8, W-4, 4), border_radius=1)
        # headlights
        pygame.draw.rect(surf, (255, 255, 200), (1,  1, 3, 2))
        pygame.draw.rect(surf, (255, 255, 200), (W-4, 1, 3, 2))
        # tail lights
        pygame.draw.rect(surf, (200, 20, 20), (1,  H-3, 3, 2))
        pygame.draw.rect(surf, (200, 20, 20), (W-4, H-3, 3, 2))

    def _draw_ambulance(self, surf, W, H):
        # White body
        pygame.draw.rect(surf, (0, 0, 0, 80), (1, 1, W-2, H-2), border_radius=4)
        pygame.draw.rect(surf, COLOR_AMBULANCE, (0, 0, W, H), border_radius=4)
        # Red side stripe
        pygame.draw.rect(surf, COLOR_AMBULANCE_CROSS, (0, H//3, W, H//5))
        # Red cross on roof
        cx, cy = W//2, H//2
        pygame.draw.rect(surf, COLOR_AMBULANCE_CROSS, (cx-1, cy-4, 3, 8))
        pygame.draw.rect(surf, COLOR_AMBULANCE_CROSS, (cx-4, cy-1, 8, 3))
        # Windshield
        pygame.draw.rect(surf, (180, 220, 255, 180), (2, 3, W-4, 5), border_radius=2)
        # Siren lights
        pygame.draw.rect(surf, (80, 80, 255), (1,   1, 3, 2))
        pygame.draw.rect(surf, (255, 80, 80), (W-4, 1, 3, 2))

    # ── movement ──────────────────────────────────────────────────────────────
    def move(self, vehicle_ahead, traffic_light_state: str, distance_to_light: float):
        target_speed = self.max_speed

        # ── car following ─────────────────────────────────────────────────────
        if vehicle_ahead is not None:
            dist = vehicle_ahead.pos.distance_to(self.pos)
            if dist < 36:
                target_speed = 0.0
            elif dist < 75:
                # smoothly match leader speed
                follow = vehicle_ahead.speed * ((dist - 36) / 39)
                target_speed = min(target_speed, follow)

        # ── traffic light ─────────────────────────────────────────────────────
        if 0 < distance_to_light < BRAKE_START:
            if traffic_light_state in ('RED', 'YELLOW'):
                if distance_to_light < BRAKE_STOP:
                    target_speed = 0.0
                else:
                    # gradual braking
                    factor = (distance_to_light - BRAKE_STOP) / (BRAKE_START - BRAKE_STOP)
                    target_speed = min(target_speed, self.max_speed * factor)

        # ── physics ───────────────────────────────────────────────────────────
        if self.speed < target_speed:
            self.speed = min(self.speed + ACCELERATION, target_speed)
        elif self.speed > target_speed:
            self.speed = max(self.speed - DECELERATION, target_speed)

        self.pos       += self.direction * self.speed
        self.rect.center = self.pos

        # ── wait tracking ─────────────────────────────────────────────────────
        if self.speed < 0.15:
            self.waiting_time += 1.0 / FPS
            self.stopped = True
        else:
            self.stopped = False

        # ── siren flicker (cosmetic) ──────────────────────────────────────────
        if self.is_ambulance:
            self._siren_tick += 1
