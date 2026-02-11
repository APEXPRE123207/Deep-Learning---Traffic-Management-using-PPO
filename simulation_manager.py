import pygame
import random
from settings import *
from vehicle import Vehicle
from road_network import RoadNetwork

class SimulationManager:
    def __init__(self):
        self.road_network = RoadNetwork()
        self.vehicles = pygame.sprite.Group()
        self.clock = pygame.time.Clock()
        self.running = True
        self.font = pygame.font.init()
        self.font = pygame.font.SysFont('Arial', 24)
        
        # Metrics
        self.score = 1000 # Starting score
        self.avg_wait_time = 0
        self.total_wait_time = 0
        self.vehicle_count = 0
        self.game_over = False

    def spawn_vehicles(self):
        # Stochastic spawning at edges
        # Edges: N (top), S (bottom), E (right), W (left)
        # We need to pick a lane that leads INTO the grid
        
        # Simplified: Spawn at map boundaries on main roads
        spawn_points = []
        
        # Find road coordinates from intersections
        # This is a bit hacky with the current grid draw logic, but reliable enough for 2x2
        # We spawn on the "incoming" lane.
        
        # Top Edge (heading South) - Nodes (0,0), (1,0), etc. => j=0
        for i in range(GRID_SIZE):
            # Index where j=0 is i*GRID_SIZE + 0
            idx = i * GRID_SIZE
            spawn_x = self.road_network.intersections[idx].pos[0] - LANE_WIDTH//2
            spawn_points.append({'x': spawn_x, 'y': -50, 'dir': (0, 1), 'lane': 'S'})
            
        # Bottom Edge (heading North) - Nodes (0, N-1), (1, N-1) => j=GRID_SIZE-1
        for i in range(GRID_SIZE):
            idx = i * GRID_SIZE + (GRID_SIZE - 1)
            spawn_x = self.road_network.intersections[idx].pos[0] + LANE_WIDTH//2
            spawn_points.append({'x': spawn_x, 'y': SCREEN_HEIGHT+50, 'dir': (0, -1), 'lane': 'N'})

        # Left Edge (heading East) - Nodes (0,0), (0,1) => i=0
        for j in range(GRID_SIZE):
            idx = 0 * GRID_SIZE + j # i=0
            spawn_y = self.road_network.intersections[idx].pos[1] + LANE_WIDTH//2
            spawn_points.append({'x': -50, 'y': spawn_y, 'dir': (1, 0), 'lane': 'E'})
            
        # Right Edge (heading West) - Nodes (N-1, 0), (N-1, 1) => i=GRID_SIZE-1
        for j in range(GRID_SIZE):
            idx = (GRID_SIZE - 1) * GRID_SIZE + j
            spawn_y = self.road_network.intersections[idx].pos[1] - LANE_WIDTH//2
            spawn_points.append({'x': SCREEN_WIDTH+50, 'y': spawn_y, 'dir': (-1, 0), 'lane': 'W'})
            
        for sp in spawn_points:
            if random.random() < SPAWN_RATE:
                # Check if spawn clear
                safe = True
                for v in self.vehicles:
                    if v.pos.distance_to((sp['x'], sp['y'])) < 60:
                        safe = False
                        break
                
                if safe:
                    is_amb = random.random() < AMBULANCE_CHANCE
                    self.vehicles.add(Vehicle(sp['x'], sp['y'], sp['dir'], is_amb))

    def update(self):
        if self.game_over: return

        self.spawn_vehicles()
        self.road_network.update()
        
        # Update Vehicles
        for v in self.vehicles:
            # Find relevant light
            # Simple logic: Find closest intersection they are approaching
            closest_light_dist = 9999
            relevant_state = 'GREEN'
            
            # This 'detection' logic needs to be robust for the grid
            # We can raycast or just check distance to all lights in direction
            
            # Simple version: Check distance to all intersections
            # If moving South, check lights North attached to intersection South of us
            
            current_int = None
            min_dist = 99999
            
            # Filter intersections that are generally 'in front'
            
            for intersection in self.road_network.intersections:
                # Vector to intersection
                vec_to_int = pygame.math.Vector2(intersection.pos) - v.pos
                distance = vec_to_int.length()
                
                # Dot product to check if it's in front
                if v.direction.dot(vec_to_int) > 0:
                    if distance < min_dist:
                        min_dist = distance
                        current_int = intersection

            if current_int and min_dist < BLOCK_SIZE: # Only care if close enough
                 # Determine which light controls this approach
                light_face = ''
                if v.direction.y > 0: light_face = 'N' # Approaching from North (heading South), hitting North face
                elif v.direction.y < 0: light_face = 'S'
                elif v.direction.x > 0: light_face = 'W'
                elif v.direction.x < 0: light_face = 'E'
                
                if light_face:
                    light = current_int.lights[light_face]
                    relevant_state = light.state
                    
                    # Flag priority
                    if v.is_ambulance and min_dist < 300: # Detection zone
                        light.trigger_priority_alert(True)
                    elif not v.is_ambulance: # Reset if civilian? No, that clears it for others.
                        # Ideally, intersection manages flags based on approachers
                        pass
                
                # Identify vehicle ahead
                vehicle_ahead = None
                closest_v_dist = 999
                for other in self.vehicles:
                    if other != v and other.direction == v.direction:
                         vec_to_other = other.pos - v.pos
                         
                         # Check if in same lane (lateral distance small)
                         lateral_dist = 0
                         if abs(v.direction.x) > 0.5: # Moving horizontal
                             lateral_dist = abs(other.pos.y - v.pos.y)
                         else: # Moving vertical
                             lateral_dist = abs(other.pos.x - v.pos.x)
                             
                         if lateral_dist < 20: # In same lane (less than lane width)
                             if v.direction.dot(vec_to_other) > 0: # Ahead
                                 d = vec_to_other.length()
                                 if d < closest_v_dist and d < 200: 
                                     closest_v_dist = d
                                     vehicle_ahead = other
                
                v.move(vehicle_ahead, relevant_state, min_dist if min_dist < 100 else 999)
            else:
                 v.move(None, 'GREEN', 999) # Open road

            # Remove vehicles off screen
            if (v.pos.x < -100 or v.pos.x > SCREEN_WIDTH + 100 or 
                v.pos.y < -100 or v.pos.y > SCREEN_HEIGHT + 100):
                v.kill()

        # Metrics
        current_wait = sum(v.waiting_time for v in self.vehicles)
        if len(self.vehicles) > 0:
            self.avg_wait_time = current_wait / len(self.vehicles)
        
        if self.avg_wait_time > GAME_OVER_THRESHOLD:
            self.game_over = True

    def draw(self, surface):
        surface.fill((30, 30, 30)) # Dark background
        self.road_network.draw(surface)
        self.vehicles.draw(surface)
        
        # UI
        score_text = self.font.render(f"Avg Wait Time: {self.avg_wait_time:.2f}", True, WHITE)
        surface.blit(score_text, (10, 10))
        
        if self.game_over:
            over_text = self.font.render("GAME OVER - CONGESTION COLLAPSE", True, RED)
            rect = over_text.get_rect(center=(SCREEN_WIDTH//2, SCREEN_HEIGHT//2))
            surface.blit(over_text, rect)

    def handle_input(self, event):
        if event.type == pygame.MOUSEBUTTONDOWN:
            clicked_int = self.road_network.get_clicked_intersection(pygame.mouse.get_pos())
            if clicked_int:
                clicked_int.switch_phase()
