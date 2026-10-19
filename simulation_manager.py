import pygame
import random
from settings import *
from vehicle import Vehicle
from road_network import RoadNetwork

class SimulationManager:

    def __init__(self):
        self.road_network = RoadNetwork()
        self.vehicles = []
        self.clock = pygame.time.Clock()
        self.running = True
        pygame.font.init()
        self.font_lg = pygame.font.SysFont('Arial', 22, bold=True)
        self.font_sm = pygame.font.SysFont('Arial', 15)
        self.game_over = False
        self.current_frame = 0
        self.last_spawn_frame = {}

    def spawn_vehicles(self):
        from road_network import ENTRY_EXIT_NODES
        entry_exit_nodes = self.road_network.get_entry_exit_nodes()
        if not entry_exit_nodes:
            return
        for start_id in entry_exit_nodes:
            if random.random() > SPAWN_RATE * 5:
                continue
            last_spawn = self.last_spawn_frame.get(start_id, -9999)
            if self.current_frame - last_spawn < MIN_SPAWN_INTERVAL:
                continue
            start_node = self.road_network.intersections[start_id]
            clear = True
            for v in self.vehicles:
                dist = ((v.pos[0] - start_node.x) ** 2 + (v.pos[1] - start_node.y) ** 2) ** 0.5
                if dist < SPAWN_CLEAR_RADIUS:
                    clear = False
                    break
            if not clear:
                continue
            start_side = None
            for (side, nodes) in ENTRY_EXIT_NODES.items():
                if start_id in nodes:
                    start_side = side
                    break
            opp_sides = {'north': 'south', 'south': 'north', 'east': 'west', 'west': 'east'}
            preferred_side = opp_sides.get(start_side)
            route = None
            dest_id = None
            for _ in range(5):
                if preferred_side and random.random() < OPPOSITE_SIDE_BIAS:
                    candidates = ENTRY_EXIT_NODES[preferred_side]
                else:
                    candidates = entry_exit_nodes
                dest_id = random.choice(candidates)
                if dest_id == start_id:
                    continue
                route = self.road_network.shortest_path(start_id, dest_id)
                if route and len(route) >= 2:
                    break
                else:
                    route = None
            if not route:
                continue
            first_edge = self.road_network.get_edge(start_id, route[1])
            if not first_edge:
                continue
            is_amb = random.random() < AMBULANCE_CHANCE
            v = Vehicle(self.road_network, route, start_id, dest_id, is_ambulance=is_amb)
            if v.active:
                self.vehicles.append(v)
                self.last_spawn_frame[start_id] = self.current_frame

    def update(self):
        if self.game_over:
            return
        self.current_frame += 1
        self.spawn_vehicles()
        for v in self.vehicles:
            v.update(self.vehicles)
        self.vehicles = [v for v in self.vehicles if v.active]

    def draw(self, surface):
        surface.fill((22, 22, 26))
        self.road_network.draw(surface)
        for v in self.vehicles:
            v.draw(surface)
        self.road_network.draw_signals(surface)
        self._draw_hud(surface)

    def _draw_hud(self, surface):
        bar = pygame.Surface((SCREEN_WIDTH, 34), pygame.SRCALPHA)
        bar.fill((0, 0, 0, 140))
        surface.blit(bar, (0, 0))
        if self.vehicles:
            avg_wait = sum((v.total_wait_frames for v in self.vehicles)) / len(self.vehicles) / 60.0
        else:
            avg_wait = 0.0
        txt = self.font_lg.render(f'Active Vehicles: {len(self.vehicles)}    |    Avg Wait: {avg_wait:.1f}s', True, WHITE)
        surface.blit(txt, (10, 6))

    def handle_input(self, event):
        if event.type == pygame.MOUSEBUTTONDOWN:
            (mouse_x, mouse_y) = pygame.mouse.get_pos()
            closest = None
            closest_dist = float('inf')
            for inter in self.road_network.intersections.values():
                dist = ((inter.x - mouse_x) ** 2 + (inter.y - mouse_y) ** 2) ** 0.5
                if dist < 40 and dist < closest_dist:
                    closest = inter
                    closest_dist = dist
            if closest:
                closest.switch_phase()
