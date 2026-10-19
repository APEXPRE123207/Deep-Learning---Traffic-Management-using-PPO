import pygame
import math
import random
from typing import List, Tuple
from settings import CAR_COLORS, DECELERATION, ACCELERATION, BRAKE_START, SAFE_DISTANCE_BUFFER, STOP_LINE_DISTANCE, ROAD_WIDTH, FADE_OUT_FRAMES
from road_network import RoadNetwork

class Vehicle:

    def __init__(self, network: RoadNetwork, route: List[int], start_id: int, dest_id: int, is_ambulance: bool=False):
        self.network = network
        self.is_ambulance = is_ambulance
        self.active = True
        self.start_id = start_id
        self.dest_id = dest_id
        self.route = route
        if len(self.route) >= 2:
            self.forward = self.route[0] < self.route[1]
        else:
            self.forward = True
        if self.is_ambulance:
            self.color = (240, 240, 240)
            self.length = 20
            self.width = 11
            self.speed_multiplier = 1.6
        else:
            self.color = random.choice(CAR_COLORS)
            self.length = 18
            self.width = 10
            self.speed_multiplier = 1.0
        self.current_edge_idx = 0
        self.progress = 0.0
        self.speed = 0.0
        (self.pos, self.angle) = self._get_interpolated_state(self.route[0], self.route[1], 0.0)
        self.wait_frames = 0
        self.total_wait_frames = 0
        self.siren_timer = 0
        self.fading_out = False
        self.fade_frames = 0

    def _current_edge(self):
        if self.current_edge_idx >= len(self.route) - 1:
            return None
        return self.network.get_edge(self.route[self.current_edge_idx], self.route[self.current_edge_idx + 1])

    def _get_interpolated_state(self, from_id: int, to_id: int, progress: float) -> Tuple[Tuple[float, float], float]:
        edge = self.network.get_edge(from_id, to_id)
        if not edge or len(edge.points) < 2:
            n = self.network.intersections[from_id]
            return ((n.x, n.y), 0.0)
        pts = edge.points
        total_len = edge.length
        target_dist = progress * total_len
        current_dist = 0.0
        target_i = len(pts) - 2
        seg_progress = 1.0
        for i in range(len(pts) - 1):
            dx = pts[i + 1][0] - pts[i][0]
            dy = pts[i + 1][1] - pts[i][1]
            dist = math.hypot(dx, dy)
            if current_dist + dist >= target_dist or i == len(pts) - 2:
                target_i = i
                seg_progress = 0.0 if dist == 0 else (target_dist - current_dist) / dist
                seg_progress = max(0.0, min(1.0, seg_progress))
                break
            current_dist += dist
        center_x = pts[target_i][0] + (pts[target_i + 1][0] - pts[target_i][0]) * seg_progress
        center_y = pts[target_i][1] + (pts[target_i + 1][1] - pts[target_i][1]) * seg_progress
        loc_dx = pts[target_i + 1][0] - pts[target_i][0]
        loc_dy = pts[target_i + 1][1] - pts[target_i][1]
        if self.forward:
            (canon_dx, canon_dy) = (loc_dx, loc_dy)
        else:
            (canon_dx, canon_dy) = (-loc_dx, -loc_dy)
        le = math.hypot(canon_dx, canon_dy)
        if le > 0:
            canon_dx /= le
            canon_dy /= le
        else:
            (canon_dx, canon_dy) = (1.0, 0.0)
        perp_x = -canon_dy
        perp_y = canon_dx
        offset = 11.0 if self.forward else -11.0
        final_x = center_x + perp_x * offset
        final_y = center_y + perp_y * offset
        angle = math.degrees(math.atan2(-loc_dy, loc_dx))
        return ((final_x, final_y), angle)

    def update(self, all_vehicles: List['Vehicle']) -> None:
        if not self.active:
            return
        if self.fading_out:
            self.fade_frames += 1
            if self.fade_frames >= FADE_OUT_FRAMES:
                self.active = False
            self._move()
            return
        edge = self._current_edge()
        if not edge:
            self.active = False
            return
        target_speed = edge.speed_limit * self.speed_multiplier
        target_speed = self._safe_distance_check(all_vehicles, target_speed)
        target_speed = self._traffic_light_check(target_speed)
        if self.speed < target_speed:
            self.speed = min(self.speed + ACCELERATION, target_speed)
        elif self.speed > target_speed:
            self.speed = max(self.speed - DECELERATION, target_speed)
        if self.speed < 0.1:
            self.wait_frames += 1
            self.total_wait_frames += 1
        else:
            self.wait_frames = 0
        self._move()
        self._check_despawn()
        if self.is_ambulance:
            self.siren_timer = (self.siren_timer + 1) % 40

    def _safe_distance_check(self, all_vehicles: List['Vehicle'], target_speed: float) -> float:
        safe_dist = self.length + SAFE_DISTANCE_BUFFER
        min_dist = self.length + 4
        edge = self._current_edge()
        for other in all_vehicles:
            if other is self or not other.active or other.fading_out:
                continue
            if other.current_edge_idx >= len(other.route) - 1:
                continue
            (self_u, self_v) = (self.route[self.current_edge_idx], self.route[self.current_edge_idx + 1])
            (oth_u, oth_v) = (other.route[other.current_edge_idx], other.route[other.current_edge_idx + 1])
            if self_u == oth_u and self_v == oth_v:
                if other.progress > self.progress:
                    dist_ahead = (other.progress - self.progress) * edge.length
                    if dist_ahead < safe_dist:
                        target_speed = min(target_speed, other.speed * 0.95)
                        if dist_ahead < min_dist:
                            target_speed = 0.0
            elif self.current_edge_idx < len(self.route) - 2:
                edge_ahead_u = self.route[self.current_edge_idx + 1]
                edge_ahead_v = self.route[self.current_edge_idx + 2]
                if oth_u == edge_ahead_u and oth_v == edge_ahead_v:
                    dist_to_inter = (1.0 - self.progress) * edge.length
                    oth_edge = self.network.get_edge(oth_u, oth_v)
                    dist_on_next = other.progress * oth_edge.length
                    dist_ahead = dist_to_inter + dist_on_next
                    if dist_ahead < safe_dist:
                        target_speed = min(target_speed, other.speed * 0.95)
                        if dist_ahead < min_dist:
                            target_speed = 0.0
        return target_speed

    def _traffic_light_check(self, target_speed: float) -> float:
        edge = self._current_edge()
        target_intersection_id = self.route[self.current_edge_idx + 1]
        prev_node_id = self.route[self.current_edge_idx]
        target_node = self.network.intersections[target_intersection_id]
        prev_node = self.network.intersections[prev_node_id]
        dist_to_center = (1.0 - self.progress) * edge.length
        if self.is_ambulance:
            target_node.request_preempt(self)
        angle = math.degrees(math.atan2(prev_node.y - target_node.y, prev_node.x - target_node.x))
        if -45 <= angle < 45:
            app = 'EAST'
        elif 45 <= angle < 135:
            app = 'SOUTH'
        elif 135 <= angle <= 180 or -180 <= angle < -135:
            app = 'WEST'
        else:
            app = 'NORTH'
        state = target_node.signals.get(app, 'GREEN')
        if state == 'RED' or state == 'YELLOW':
            if dist_to_center <= BRAKE_START:
                if self.is_ambulance and self.wait_frames > 90:
                    target_speed = min(target_speed, edge.speed_limit * self.speed_multiplier * 0.4)
                elif dist_to_center >= STOP_LINE_DISTANCE - 2:
                    if dist_to_center <= STOP_LINE_DISTANCE + 2:
                        target_speed = 0.0
                    else:
                        frac = (dist_to_center - STOP_LINE_DISTANCE) / (BRAKE_START - STOP_LINE_DISTANCE)
                        max_speed = edge.speed_limit * self.speed_multiplier
                        target_speed = min(target_speed, max_speed * frac)
        return target_speed

    def _move(self) -> None:
        edge = self._current_edge()
        if edge and edge.length > 0:
            self.progress += self.speed / edge.length
        if self.progress >= 1.0:
            self.current_edge_idx += 1
            if self.current_edge_idx >= len(self.route) - 1:
                self.progress = 1.0
            else:
                self.progress = 0.0
                (curr_u, curr_v) = (self.route[self.current_edge_idx], self.route[self.current_edge_idx + 1])
                self.forward = curr_u < curr_v
        if self.current_edge_idx < len(self.route) - 1:
            (u, v) = (self.route[self.current_edge_idx], self.route[self.current_edge_idx + 1])
            (self.pos, self.angle) = self._get_interpolated_state(u, v, self.progress)

    def _check_despawn(self) -> None:
        if self.current_edge_idx >= len(self.route) - 1:
            dest_node = self.network.intersections[self.dest_id]
            if dest_node.is_entry_exit:
                if not self.fading_out:
                    self.fading_out = True
                    self.fade_frames = 0
            else:
                self.active = False

    def draw(self, surface: pygame.Surface) -> None:
        if not self.active:
            return
        alpha = 255
        if self.fading_out:
            alpha = max(0, 255 - int(self.fade_frames / FADE_OUT_FRAMES * 255))
        if alpha == 0:
            return
        shadow_surf = pygame.Surface((self.length, self.width), pygame.SRCALPHA)
        shadow_surf.fill((0, 0, 0, int(80 * (alpha / 255.0))))
        rotated_shadow = pygame.transform.rotate(shadow_surf, self.angle)
        shadow_rect = rotated_shadow.get_rect(center=(self.pos[0] + 2, self.pos[1] + 2))
        surface.blit(rotated_shadow, shadow_rect.topleft)
        veh_surf = pygame.Surface((self.length, self.width), pygame.SRCALPHA)
        pygame.draw.rect(veh_surf, (20, 20, 20, alpha), (0, 0, self.length, self.width))
        pygame.draw.rect(veh_surf, (*self.color[:3], alpha), (1, 1, self.length - 2, self.width - 2))
        if self.is_ambulance:
            cross_color = (220, 30, 30, alpha)
            (cx, cy) = (self.length // 2, self.width // 2)
            pygame.draw.rect(veh_surf, cross_color, (cx - 2, cy - 4, 4, 8))
            pygame.draw.rect(veh_surf, cross_color, (cx - 4, cy - 2, 8, 4))
            base_light = (240, 240, 240) if self.siren_timer < 20 else (30, 80, 220)
            pygame.draw.circle(veh_surf, (*base_light, alpha), (self.length - 3, 3), 2)
            pygame.draw.circle(veh_surf, (*base_light, alpha), (self.length - 3, self.width - 4), 2)
        rotated_veh = pygame.transform.rotate(veh_surf, self.angle)
        veh_rect = rotated_veh.get_rect(center=self.pos)
        surface.blit(rotated_veh, veh_rect.topleft)
