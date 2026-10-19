import pygame
import math
import random
import heapq
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional
from settings import ASPHALT, ASPHALT_DARK, SIDEWALK, ROAD_WIDTH, GREEN_DURATION, YELLOW_DURATION, ALL_RED_DURATION, SIGNAL_HEAD_W, SIGNAL_HEAD_H, SIGNAL_LIGHT_R
COLOURS = {'arterial': ASPHALT, 'collector': (48, 48, 54), 'residential': (44, 44, 50)}
ENTRY_EXIT_NODES = {'north': [7, 11], 'south': [3, 6, 10], 'west': [0], 'east': [14]}
ALL_ENTRY_EXIT = [node for nodes in ENTRY_EXIT_NODES.values() for node in nodes]

@dataclass
class Edge:
    to: int
    speed_limit: float
    length: float
    road_type: str
    points: List[Tuple[float, float]]

class Intersection:

    def __init__(self, id: int, x: float, y: float, road_type: str='residential'):
        self.id = id
        self.x = x
        self.y = y
        self.road_type = road_type
        self.edges_in: List[int] = []
        self.edges_out: List[int] = []
        self.is_entry_exit = self.id in ALL_ENTRY_EXIT
        self.switching = False
        self.signals: Dict[str, str] = {}
        self.active_phases: List[str] = []
        self.phase_index: int = 0
        self.phase_timer: int = 0
        self.phase_state: str = 'GREEN'

    def build_signals(self, network: 'RoadNetwork') -> None:
        directions = {'NORTH': False, 'EAST': False, 'SOUTH': False, 'WEST': False}
        neighbors = set(self.edges_in + self.edges_out)
        for n_id in neighbors:
            n = network.intersections[n_id]
            angle = math.degrees(math.atan2(n.y - self.y, n.x - self.x))
            if -45 <= angle < 45:
                directions['EAST'] = True
            elif 45 <= angle < 135:
                directions['SOUTH'] = True
            elif 135 <= angle <= 180 or -180 <= angle < -135:
                directions['WEST'] = True
            elif -135 <= angle < -45:
                directions['NORTH'] = True
        for d in ['NORTH', 'EAST', 'SOUTH', 'WEST']:
            if directions[d]:
                self.active_phases.append(d)
        if self.active_phases:
            self._update_signals()

    def update(self) -> None:
        if not self.active_phases:
            return
        self.phase_timer += 1
        if self.phase_state == 'GREEN':
            if self.phase_timer >= GREEN_DURATION:
                self.phase_state = 'YELLOW'
                self.phase_timer = 0
        elif self.phase_state == 'YELLOW':
            if self.phase_timer >= YELLOW_DURATION:
                self.phase_state = 'ALL_RED'
                self.phase_timer = 0
        elif self.phase_state == 'ALL_RED':
            if self.phase_timer >= ALL_RED_DURATION:
                self.phase_index = (self.phase_index + 1) % len(self.active_phases)
                self.phase_state = 'GREEN'
                self.phase_timer = 0
        self._update_signals()

    def _update_signals(self) -> None:
        for direction in self.active_phases:
            self.signals[direction] = 'RED'
        if not self.active_phases:
            return
        current = self.active_phases[self.phase_index]
        if self.phase_state == 'GREEN':
            self.signals[current] = 'GREEN'
        elif self.phase_state == 'YELLOW':
            self.signals[current] = 'YELLOW'

    def switch_phase(self) -> None:
        if not self.active_phases:
            return
        self.phase_index = (self.phase_index + 1) % len(self.active_phases)
        self.phase_state = 'GREEN'
        self.phase_timer = 0
        self._update_signals()

    def request_preempt(self, vehicle) -> None:
        pass

class RoadNetwork:

    def __init__(self):
        self.intersections: Dict[int, Intersection] = {}
        self.edges: Dict[int, List[Edge]] = {}
        self._build_network()
        for node in self.intersections.values():
            node.build_signals(self)

    def _build_network(self) -> None:
        nodes_coords = {0: (100, 550), 1: (280, 550), 2: (280, 380), 3: (280, 720), 4: (460, 550), 5: (460, 380), 6: (460, 720), 7: (460, 200), 8: (640, 550), 9: (640, 380), 10: (640, 720), 11: (640, 200), 12: (820, 550), 13: (820, 380), 14: (1000, 550)}
        for (n_id, (x, y)) in nodes_coords.items():
            self.intersections[n_id] = Intersection(n_id, float(x), float(y))
            self.edges[n_id] = []

        def add_bidirectional(n1: int, n2: int, speed_limit: float, road_type: str):
            self._add_edge(n1, n2, speed_limit, road_type)
            self._add_edge(n2, n1, speed_limit, road_type)
        for (a, b) in [(0, 1), (1, 4), (4, 8), (8, 12), (12, 14)]:
            add_bidirectional(a, b, 2.4, 'arterial')
        for (a, b) in [(1, 2), (1, 3), (4, 5), (4, 6), (8, 9), (8, 10), (12, 13)]:
            add_bidirectional(a, b, 1.6, 'collector')
        for (a, b) in [(2, 5), (5, 9), (9, 13), (3, 6), (6, 10)]:
            add_bidirectional(a, b, 1.6, 'collector')
        for (a, b) in [(2, 7), (7, 11), (11, 9), (5, 7)]:
            add_bidirectional(a, b, 1.0, 'residential')
        for (a, b) in [(2, 4), (4, 9), (6, 8), (8, 13)]:
            add_bidirectional(a, b, 1.6, 'collector')

    def _add_edge(self, fr: int, to: int, speed_limit: float, road_type: str) -> None:
        n1 = self.intersections[fr]
        n2 = self.intersections[to]
        dx = n2.x - n1.x
        dy = n2.y - n1.y
        dist = math.hypot(dx, dy)
        length = max(1.0, dist + random.uniform(-10, 10))
        points = [(n1.x, n1.y)]
        if dist > 300:
            mid_x = (n1.x + n2.x) / 2
            mid_y = (n1.y + n2.y) / 2
            perp_x = -dy / dist
            perp_y = dx / dist
            offset = random.uniform(15, 25) * random.choice([-1, 1])
            points.append((mid_x + perp_x * offset, mid_y + perp_y * offset))
        points.append((n2.x, n2.y))
        edge = Edge(to=to, speed_limit=speed_limit, length=length, road_type=road_type, points=points)
        self.edges[fr].append(edge)
        if to not in self.intersections[fr].edges_out:
            self.intersections[fr].edges_out.append(to)
        if fr not in self.intersections[to].edges_in:
            self.intersections[to].edges_in.append(fr)
        type_weight = {'residential': 1, 'collector': 2, 'arterial': 3}
        dest_node = self.intersections[to]
        curr_dest_w = type_weight.get(dest_node.road_type, 0)
        curr_edge_w = type_weight.get(road_type, 0)
        if curr_edge_w > curr_dest_w:
            dest_node.road_type = road_type
        src_node = self.intersections[fr]
        curr_src_w = type_weight.get(src_node.road_type, 0)
        if curr_edge_w > curr_src_w:
            src_node.road_type = road_type

    def update(self) -> None:
        for node in self.intersections.values():
            node.update()

    def get_neighbors(self, node_id: int) -> List[int]:
        return [e.to for e in self.edges.get(node_id, [])]

    def get_entry_exit_nodes(self) -> List[int]:
        return [n_id for (n_id, node) in self.intersections.items() if node.is_entry_exit]

    def get_edge(self, from_id: int, to_id: int) -> Optional[Edge]:
        for edge in self.edges.get(from_id, []):
            if edge.to == to_id:
                return edge
        return None

    def shortest_path(self, start: int, end: int) -> List[int]:
        pq = [(0.0, [start])]
        visited = set()
        while pq:
            (time, path) = heapq.heappop(pq)
            curr = path[-1]
            if curr == end:
                return path
            if curr in visited:
                continue
            visited.add(curr)
            for edge in self.edges.get(curr, []):
                if edge.to not in visited:
                    travel_time = edge.length / edge.speed_limit
                    heapq.heappush(pq, (time + travel_time, path + [edge.to]))
        return []

    def draw(self, surface: pygame.Surface) -> None:
        drawn_edges = set()
        for (fr, edges) in self.edges.items():
            for edge in edges:
                canonical = tuple(sorted([fr, edge.to]))
                if canonical in drawn_edges:
                    continue
                drawn_edges.add(canonical)
                color = COLOURS.get(edge.road_type, COLOURS['residential'])
                p = edge.points
                if len(p) == 2:
                    pygame.draw.line(surface, SIDEWALK, p[0], p[1], ROAD_WIDTH + 6)
                    pygame.draw.line(surface, color, p[0], p[1], ROAD_WIDTH)
                else:
                    pygame.draw.lines(surface, SIDEWALK, False, p, ROAD_WIDTH + 6)
                    pygame.draw.lines(surface, color, False, p, ROAD_WIDTH)
        drawn_edges.clear()
        for (fr, edges) in self.edges.items():
            for edge in edges:
                canonical = tuple(sorted([fr, edge.to]))
                if canonical in drawn_edges:
                    continue
                drawn_edges.add(canonical)
                points = edge.points
                if len(points) == 2:
                    self._draw_edge_geometry(surface, points[0], points[1])
                else:
                    for i in range(len(points) - 1):
                        self._draw_edge_geometry(surface, points[i], points[i + 1])
        for (n_id, node) in self.intersections.items():
            box_size = 52
            rect_x = node.x - box_size / 2
            rect_y = node.y - box_size / 2
            pygame.draw.rect(surface, ASPHALT_DARK, (rect_x, rect_y, box_size, box_size))
            if node.is_entry_exit:
                neighbor_id = None
                if node.edges_out:
                    neighbor_id = node.edges_out[0]
                elif node.edges_in:
                    neighbor_id = node.edges_in[0]
                if neighbor_id is not None:
                    neighbor = self.intersections[neighbor_id]
                    dx = neighbor.x - node.x
                    dy = neighbor.y - node.y
                    dist = math.hypot(dx, dy)
                    if dist > 0:
                        px = -dy / dist
                        py = dx / dist
                        half_w = ROAD_WIDTH / 2 + 4
                        start_pos = (node.x + px * half_w, node.y + py * half_w)
                        end_pos = (node.x - px * half_w, node.y - py * half_w)
                        self._draw_dashed_line(surface, (80, 200, 80), start_pos, end_pos, 2, 8, 8)

    def draw_signals(self, surface: pygame.Surface) -> None:
        for node in self.intersections.values():
            if not node.active_phases:
                continue
            (cx, cy) = (node.x, node.y)
            for direction in node.active_phases:
                state = node.signals.get(direction, 'RED')
                if direction == 'NORTH':
                    (sx, sy) = (cx + 11, cy - 30)
                    angle = 180
                elif direction == 'SOUTH':
                    (sx, sy) = (cx - 11, cy + 30)
                    angle = 0
                elif direction == 'EAST':
                    (sx, sy) = (cx + 30, cy + 11)
                    angle = 90
                elif direction == 'WEST':
                    (sx, sy) = (cx - 30, cy - 11)
                    angle = -90
                else:
                    continue
                box_color = (15, 15, 15)
                head_surf = pygame.Surface((SIGNAL_HEAD_W, SIGNAL_HEAD_H), pygame.SRCALPHA)
                pygame.draw.rect(head_surf, box_color, (0, 0, SIGNAL_HEAD_W, SIGNAL_HEAD_H), border_radius=3)
                c_x = SIGNAL_HEAD_W // 2
                spc = 10
                (y_r, y_y, y_g) = (8, 8 + spc, 8 + spc * 2)
                col_r = (255, 30, 30) if state == 'RED' else (60, 0, 0)
                col_y = (255, 200, 30) if state == 'YELLOW' else (60, 60, 0)
                col_g = (30, 255, 30) if state == 'GREEN' else (0, 60, 0)
                pygame.draw.circle(head_surf, col_r, (c_x, y_r), SIGNAL_LIGHT_R)
                pygame.draw.circle(head_surf, col_y, (c_x, y_y), SIGNAL_LIGHT_R)
                pygame.draw.circle(head_surf, col_g, (c_x, y_g), SIGNAL_LIGHT_R)
                rotated_head = pygame.transform.rotate(head_surf, angle)
                rect = rotated_head.get_rect(center=(sx, sy))
                surface.blit(rotated_head, rect.topleft)

    def _draw_edge_geometry(self, surface, start_pos, end_pos) -> None:
        (x1, y1) = start_pos
        (x2, y2) = end_pos
        dx = x2 - x1
        dy = y2 - y1
        dist = math.hypot(dx, dy)
        if dist == 0:
            return
        pygame.draw.line(surface, (255, 255, 255), (x1, y1), (x2, y2), 2)
        (px, py) = (-dy / dist, dx / dist)
        (r1_1, r2_1) = ((x1 + px * 22, y1 + py * 22), (x2 + px * 22, y2 + py * 22))
        (r1_2, r2_2) = ((x1 - px * 22, y1 - py * 22), (x2 - px * 22, y2 - py * 22))
        self._draw_dashed_line(surface, (180, 180, 180), r1_1, r2_1, 1, 12, 10)
        self._draw_dashed_line(surface, (180, 180, 180), r1_2, r2_2, 1, 12, 10)

    def _draw_dashed_line(self, surface, color, start_pos, end_pos, width, dash_length, gap_length) -> None:
        (x1, y1) = start_pos
        (x2, y2) = end_pos
        dl = math.hypot(x2 - x1, y2 - y1)
        if dl == 0:
            return
        dx = (x2 - x1) / dl
        dy = (y2 - y1) / dl
        dashes = int(dl / (dash_length + gap_length))
        for i in range(dashes):
            start = (x1 + i * (dash_length + gap_length) * dx, y1 + i * (dash_length + gap_length) * dy)
            end = (x1 + (i * (dash_length + gap_length) + dash_length) * dx, y1 + (i * (dash_length + gap_length) + dash_length) * dy)
            pygame.draw.line(surface, color, start, end, width)
