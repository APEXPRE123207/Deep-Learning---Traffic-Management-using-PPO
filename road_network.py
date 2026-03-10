import pygame
import math
from settings import *
from traffic_light import TrafficLight


class Intersection:
    def __init__(self, grid_x, grid_y, x, y):
        self.grid_pos     = (grid_x, grid_y)
        self.pos          = (x, y)
        self.lights       = {
            'N': TrafficLight(x, y, 'N'),
            'S': TrafficLight(x, y, 'S'),
            'E': TrafficLight(x, y, 'E'),
            'W': TrafficLight(x, y, 'W'),
        }
        self.current_phase = 'NS_GREEN'
        self.switching     = False
        self.sub_phase     = 'YELLOW'
        self.switch_timer  = 0
        self.set_lights('GREEN', 'RED')

    # ── light state helpers ───────────────────────────────────────────────────
    def set_lights(self, ns_state, ew_state):
        self.lights['N'].state = ns_state
        self.lights['S'].state = ns_state
        self.lights['E'].state = ew_state
        self.lights['W'].state = ew_state

    def reset_priority_flags(self):
        """Call once per frame BEFORE setting flags from vehicle positions."""
        for light in self.lights.values():
            light.has_priority_flag = False

    # ── phase switching ───────────────────────────────────────────────────────
    # Transition: GREEN → YELLOW → ALL_RED (clearance) → GREEN (other dir)
    def switch_phase(self):
        if self.switching:
            return
        self.switching    = True
        self.sub_phase    = 'YELLOW'
        self.switch_timer = YELLOW_DURATION
        if self.current_phase == 'NS_GREEN':
            self.set_lights('YELLOW', 'RED')
        else:
            self.set_lights('RED', 'YELLOW')

    def update(self):
        if not self.switching:
            return
        self.switch_timer -= 1
        if self.switch_timer > 0:
            return

        if self.sub_phase == 'YELLOW':
            # Yellow done → all-red clearance gap
            self.sub_phase    = 'ALL_RED'
            self.switch_timer = ALL_RED_DURATION
            self.set_lights('RED', 'RED')

        elif self.sub_phase == 'ALL_RED':
            # Clearance done → new green
            self.switching = False
            if self.current_phase == 'NS_GREEN':
                self.current_phase = 'EW_GREEN'
                self.set_lights('RED', 'GREEN')
            else:
                self.current_phase = 'NS_GREEN'
                self.set_lights('GREEN', 'RED')

    def draw(self, surface):
        for light in self.lights.values():
            light.draw(surface)


class RoadNetwork:
    def __init__(self):
        self.intersections = []
        self.generate_grid()

    def generate_grid(self):
        start_x = (SCREEN_WIDTH  - (GRID_SIZE - 1) * BLOCK_SIZE) // 2
        start_y = (SCREEN_HEIGHT - (GRID_SIZE - 1) * BLOCK_SIZE) // 2
        for i in range(GRID_SIZE):
            for j in range(GRID_SIZE):
                x = start_x + i * BLOCK_SIZE
                y = start_y + j * BLOCK_SIZE
                self.intersections.append(Intersection(i, j, x, y))

    def update(self):
        for inter in self.intersections:
            inter.update()

    # ── drawing ───────────────────────────────────────────────────────────────
    def draw(self, surface):
        self._draw_roads(surface)
        self._draw_lane_markings(surface)
        self._draw_crosswalks(surface)
        for inter in self.intersections:
            inter.draw(surface)

    def _draw_roads(self, surface):
        for inter in self.intersections:
            x, y = inter.pos
            # Sidewalk / curb strip (slightly wider than road)
            sw = 4
            pygame.draw.rect(surface, SIDEWALK,
                             (0, y - LANE_WIDTH - sw,
                              SCREEN_WIDTH, ROAD_WIDTH + sw * 2))
            pygame.draw.rect(surface, SIDEWALK,
                             (x - LANE_WIDTH - sw, 0,
                              ROAD_WIDTH + sw * 2, SCREEN_HEIGHT))

        for inter in self.intersections:
            x, y = inter.pos
            # Road surface
            pygame.draw.rect(surface, ASPHALT,
                             (0, y - LANE_WIDTH, SCREEN_WIDTH, ROAD_WIDTH))
            pygame.draw.rect(surface, ASPHALT,
                             (x - LANE_WIDTH, 0, ROAD_WIDTH, SCREEN_HEIGHT))
            # Intersection box (slightly darker)
            pygame.draw.rect(surface, ASPHALT_DARK,
                             (x - LANE_WIDTH, y - LANE_WIDTH,
                              ROAD_WIDTH, ROAD_WIDTH))

    def _draw_lane_markings(self, surface):
        dash_len = 18
        gap_len  = 12
        unit     = dash_len + gap_len

        for inter in self.intersections:
            x, y = inter.pos

            # ── horizontal centre dashes (yellow) ─────────────────────────────
            # Only draw between intersections and at edges (not inside junction box)
            for seg_x in range(0, SCREEN_WIDTH, unit):
                # skip inside intersection box
                skip = any(
                    abs(seg_x - ix) < LANE_WIDTH
                    for ix, _ in [i.pos for i in self.intersections]
                )
                if not skip:
                    pygame.draw.line(surface, LANE_MARK,
                                     (seg_x, y),
                                     (min(seg_x + dash_len, SCREEN_WIDTH), y), 2)

            # ── vertical centre dashes ────────────────────────────────────────
            for seg_y in range(0, SCREEN_HEIGHT, unit):
                skip = any(
                    abs(seg_y - iy) < LANE_WIDTH
                    for _, iy in [i.pos for i in self.intersections]
                )
                if not skip:
                    pygame.draw.line(surface, LANE_MARK,
                                     (x, seg_y),
                                     (x, min(seg_y + dash_len, SCREEN_HEIGHT)), 2)

            # ── white edge lines ──────────────────────────────────────────────
            pygame.draw.line(surface, EDGE_MARK,
                             (0, y - LANE_WIDTH), (SCREEN_WIDTH, y - LANE_WIDTH), 1)
            pygame.draw.line(surface, EDGE_MARK,
                             (0, y + LANE_WIDTH), (SCREEN_WIDTH, y + LANE_WIDTH), 1)
            pygame.draw.line(surface, EDGE_MARK,
                             (x - LANE_WIDTH, 0), (x - LANE_WIDTH, SCREEN_HEIGHT), 1)
            pygame.draw.line(surface, EDGE_MARK,
                             (x + LANE_WIDTH, 0), (x + LANE_WIDTH, SCREEN_HEIGHT), 1)

    def _draw_crosswalks(self, surface):
        stripe_w  = 5
        stripe_gap = 4
        unit      = stripe_w + stripe_gap
        n_stripes = 4

        for inter in self.intersections:
            x, y = inter.pos
            lw   = LANE_WIDTH

            # North side crosswalk (top of intersection)
            for k in range(n_stripes):
                sx = x - lw + k * unit + 2
                pygame.draw.rect(surface, CROSSWALK,
                                 (sx, y - lw - 8, stripe_w, 8), border_radius=1)

            # South side crosswalk
            for k in range(n_stripes):
                sx = x - lw + k * unit + 2
                pygame.draw.rect(surface, CROSSWALK,
                                 (sx, y + lw, stripe_w, 8), border_radius=1)

            # West side crosswalk
            for k in range(n_stripes):
                sy = y - lw + k * unit + 2
                pygame.draw.rect(surface, CROSSWALK,
                                 (x - lw - 8, sy, 8, stripe_w), border_radius=1)

            # East side crosswalk
            for k in range(n_stripes):
                sy = y - lw + k * unit + 2
                pygame.draw.rect(surface, CROSSWALK,
                                 (x + lw, sy, 8, stripe_w), border_radius=1)

    def get_clicked_intersection(self, mouse_pos):
        for inter in self.intersections:
            ix, iy = inter.pos
            if math.hypot(ix - mouse_pos[0], iy - mouse_pos[1]) < 60:
                return inter
        return None
