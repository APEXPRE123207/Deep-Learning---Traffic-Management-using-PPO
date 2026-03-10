import pygame
import random
from settings import *
from vehicle import Vehicle
from road_network import RoadNetwork


class SimulationManager:
    def __init__(self):
        self.road_network = RoadNetwork()
        self.vehicles     = pygame.sprite.Group()
        self.clock        = pygame.time.Clock()
        self.running      = True

        pygame.font.init()
        self.font_lg = pygame.font.SysFont('Arial', 22, bold=True)
        self.font_sm = pygame.font.SysFont('Arial', 15)

        # Metrics
        self.avg_wait_time = 0.0
        self.game_over     = False

    # ── spawning ──────────────────────────────────────────────────────────────
    def spawn_vehicles(self):
        spawn_points = []

        # Top edge → heading South
        for i in range(GRID_SIZE):
            idx     = i * GRID_SIZE
            spawn_x = self.road_network.intersections[idx].pos[0] - LANE_WIDTH // 2
            spawn_points.append({'x': spawn_x, 'y': -50, 'dir': (0, 1)})

        # Bottom edge → heading North
        for i in range(GRID_SIZE):
            idx     = i * GRID_SIZE + (GRID_SIZE - 1)
            spawn_x = self.road_network.intersections[idx].pos[0] + LANE_WIDTH // 2
            spawn_points.append({'x': spawn_x, 'y': SCREEN_HEIGHT + 50, 'dir': (0, -1)})

        # Left edge → heading East
        for j in range(GRID_SIZE):
            idx     = j                  # i=0
            spawn_y = self.road_network.intersections[idx].pos[1] + LANE_WIDTH // 2
            spawn_points.append({'x': -50, 'y': spawn_y, 'dir': (1, 0)})

        # Right edge → heading West
        for j in range(GRID_SIZE):
            idx     = (GRID_SIZE - 1) * GRID_SIZE + j
            spawn_y = self.road_network.intersections[idx].pos[1] - LANE_WIDTH // 2
            spawn_points.append({'x': SCREEN_WIDTH + 50, 'y': spawn_y, 'dir': (-1, 0)})

        for sp in spawn_points:
            if random.random() < SPAWN_RATE:
                sx, sy = sp['x'], sp['y']
                # Check spawn clear
                if all(v.pos.distance_to((sx, sy)) >= 60 for v in self.vehicles):
                    is_amb = random.random() < AMBULANCE_CHANCE
                    self.vehicles.add(Vehicle(sx, sy, sp['dir'], is_amb))

    # ── main update ───────────────────────────────────────────────────────────
    def update(self):
        if self.game_over:
            return

        self.spawn_vehicles()
        self.road_network.update()

        # ── FIX: reset ALL ambulance flags before checking ────────────────────
        for inter in self.road_network.intersections:
            inter.reset_priority_flags()

        # ── vehicle logic ─────────────────────────────────────────────────────
        vehicles_list = list(self.vehicles)

        for v in vehicles_list:
            # Find nearest intersection in front of vehicle
            nearest_inter = None
            nearest_dist  = float('inf')

            for inter in self.road_network.intersections:
                vec_to_int = pygame.math.Vector2(inter.pos) - v.pos
                if v.direction.dot(vec_to_int) > 0:      # must be ahead
                    d = vec_to_int.length()
                    if d < nearest_dist:
                        nearest_dist  = d
                        nearest_inter = inter

            # Determine which light face this vehicle approaches
            light_state = 'GREEN'
            if nearest_inter and nearest_dist < BLOCK_SIZE:
                dx, dy    = v.direction.x, v.direction.y
                # Face name = where the vehicle is coming FROM
                if   dy > 0.5:  light_face = 'N'   # heading south → N face
                elif dy < -0.5: light_face = 'S'   # heading north → S face
                elif dx > 0.5:  light_face = 'W'   # heading east  → W face
                elif dx < -0.5: light_face = 'E'   # heading west  → E face
                else:           light_face = 'N'

                light       = nearest_inter.lights[light_face]
                light_state = light.state

                # ── FIX: only set ambulance flag when ambulance is actually here
                if v.is_ambulance and nearest_dist < 300:
                    light.trigger_priority_alert(True)

            # Find nearest vehicle ahead in same lane
            vehicle_ahead = None
            closest_ahead = float('inf')

            for other in vehicles_list:
                if other is v:
                    continue
                # Must be same direction
                if other.direction.dot(v.direction) < 0.99:
                    continue
                vec_to_other = other.pos - v.pos
                if v.direction.dot(vec_to_other) <= 0:
                    continue   # not ahead
                # Same lane: lateral offset small
                if abs(v.direction.x) > 0.5:
                    lateral = abs(other.pos.y - v.pos.y)
                else:
                    lateral = abs(other.pos.x - v.pos.x)
                if lateral > 22:
                    continue
                d = vec_to_other.length()
                if d < closest_ahead and d < 200:
                    closest_ahead = d
                    vehicle_ahead = other

            # Only apply light braking if the car hasn't yet entered the
            # intersection box (dist > LANE_WIDTH).  Once inside, let it go.
            if nearest_inter and LANE_WIDTH < nearest_dist < BLOCK_SIZE:
                dist_arg = nearest_dist
            else:
                dist_arg = 9999   # inside box or no intersection ahead → free
            v.move(vehicle_ahead, light_state, dist_arg)

            # Cull off-screen
            if (v.pos.x < -120 or v.pos.x > SCREEN_WIDTH  + 120 or
                v.pos.y < -120 or v.pos.y > SCREEN_HEIGHT + 120):
                v.kill()

        # ── metrics ───────────────────────────────────────────────────────────
        if self.vehicles:
            self.avg_wait_time = (sum(v.waiting_time for v in self.vehicles)
                                  / len(self.vehicles))

        if self.avg_wait_time > GAME_OVER_THRESHOLD:
            self.game_over = True

    # ── drawing ───────────────────────────────────────────────────────────────
    def draw(self, surface):
        surface.fill(ROAD_BG)
        self.road_network.draw(surface)
        self.vehicles.draw(surface)
        self._draw_hud(surface)

    def _draw_hud(self, surface):
        # Slim semi-transparent bar at top
        bar = pygame.Surface((SCREEN_WIDTH, 34), pygame.SRCALPHA)
        bar.fill((0, 0, 0, 140))
        surface.blit(bar, (0, 0))

        wait_col = (GREEN if self.avg_wait_time < 60
                    else YELLOW if self.avg_wait_time < 130
                    else RED)
        txt = self.font_lg.render(
            f"Avg Wait: {self.avg_wait_time:.1f}s    "
            f"Vehicles: {len(self.vehicles)}",
            True, wait_col
        )
        surface.blit(txt, (10, 6))

        if self.game_over:
            # Dark overlay
            overlay = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.SRCALPHA)
            overlay.fill((0, 0, 0, 160))
            surface.blit(overlay, (0, 0))
            msg = self.font_lg.render("GAME OVER — CONGESTION COLLAPSE", True, RED)
            r   = msg.get_rect(center=(SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2))
            surface.blit(msg, r)

    def handle_input(self, event):
        if event.type == pygame.MOUSEBUTTONDOWN:
            clicked = self.road_network.get_clicked_intersection(
                pygame.mouse.get_pos()
            )
            if clicked:
                clicked.switch_phase()
