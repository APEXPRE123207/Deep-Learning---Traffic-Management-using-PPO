import pygame
from settings import *


class TrafficLight(pygame.sprite.Sprite):
    """
    Draws a proper signal head: dark housing + three signal circles.
    Only the active colour is fully lit; others are dim.
    """

    # Signal colours: (active, dim)
    _COLORS = {
        'RED':    ((220,  40,  40), ( 80,  15,  15)),
        'YELLOW': ((220, 200,  30), ( 80,  70,  10)),
        'GREEN':  (( 40, 210,  80), ( 10,  70,  25)),
    }

    def __init__(self, x, y, orientation):
        super().__init__()
        self.orientation       = orientation
        self.state             = 'RED'
        self.timer             = 0
        self.has_priority_flag = False

        # Position the housing relative to intersection centre
        offset = LANE_WIDTH - 4        # just inside the road edge
        if orientation == 'N':
            self.hx, self.hy = x - LANE_WIDTH // 2, y - offset
        elif orientation == 'S':
            self.hx, self.hy = x + LANE_WIDTH // 2, y + offset
        elif orientation == 'E':
            self.hx, self.hy = x + offset, y - LANE_WIDTH // 2
        elif orientation == 'W':
            self.hx, self.hy = x - offset, y + LANE_WIDTH // 2

        # Housing size
        self.hw, self.hh = 10, 26    # width, height of signal box

    # ─────────────────────────────────────────────────────────────────────────
    def trigger_priority_alert(self, active: bool):
        self.has_priority_flag = active

    def draw(self, surface):
        hx, hy = int(self.hx - self.hw // 2), int(self.hy - self.hh // 2)

        # ── housing ───────────────────────────────────────────────────────────
        pygame.draw.rect(surface, (20, 20, 22),
                         (hx - 1, hy - 1, self.hw + 2, self.hh + 2),
                         border_radius=3)
        pygame.draw.rect(surface, (35, 35, 40),
                         (hx, hy, self.hw, self.hh),
                         border_radius=2)

        # ── three signal circles: R / Y / G (top to bottom) ──────────────────
        r = 3
        cx = hx + self.hw // 2
        positions = [hy + 4, hy + self.hh // 2, hy + self.hh - 6]
        states    = ['RED', 'YELLOW', 'GREEN']

        for sy, sig in zip(positions, states):
            active_c, dim_c = self._COLORS[sig]
            color = active_c if self.state == sig else dim_c
            pygame.draw.circle(surface, color, (cx, sy), r)
            # small glow on active
            if self.state == sig:
                glow = (*color, 60)
                glow_s = pygame.Surface((r*4, r*4), pygame.SRCALPHA)
                pygame.draw.circle(glow_s, glow, (r*2, r*2), r*2)
                surface.blit(glow_s, (cx - r*2, sy - r*2),
                             special_flags=pygame.BLEND_RGBA_ADD)

        # ── ambulance priority ring ───────────────────────────────────────────
        if self.has_priority_flag:
            pygame.draw.rect(surface, (255, 220, 0),
                             (hx - 2, hy - 2, self.hw + 4, self.hh + 4),
                             2, border_radius=3)
