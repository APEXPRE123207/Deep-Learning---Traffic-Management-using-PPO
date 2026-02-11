import pygame
import math
from settings import *
from traffic_light import TrafficLight

class Intersection:
    def __init__(self, grid_x, grid_y, x, y):
        self.grid_pos = (grid_x, grid_y)
        self.pos = (x, y)
        self.lights = {
            'N': TrafficLight(x, y, 'N'),
            'S': TrafficLight(x, y, 'S'),
            'E': TrafficLight(x, y, 'E'),
            'W': TrafficLight(x, y, 'W')
        }
        self.current_phase = 'NS_GREEN' # or 'EW_GREEN'
        self.switching = False
        self.switch_timer = 0

        # Set initial states
        self.set_lights('GREEN', 'RED') # NS Green, EW Red

    def set_lights(self, ns_state, ew_state):
        self.lights['N'].state = ns_state
        self.lights['S'].state = ns_state
        self.lights['E'].state = ew_state
        self.lights['W'].state = ew_state

    def switch_phase(self):
        if self.switching: return # Already switching
        
        self.switching = True
        self.switch_timer = YELLOW_DURATION
        
        # Transition to Yellow first
        if self.current_phase == 'NS_GREEN':
            self.set_lights('YELLOW', 'RED')
        else:
            self.set_lights('RED', 'YELLOW')

    def update(self):
        if self.switching:
            self.switch_timer -= 1
            if self.switch_timer <= 0:
                self.switching = False
                # Complete the switch
                if self.current_phase == 'NS_GREEN':
                    self.current_phase = 'EW_GREEN'
                    self.set_lights('RED', 'GREEN')
                else:
                    self.current_phase = 'NS_GREEN'
                    self.set_lights('GREEN', 'RED')

    def draw(self, surface):
        # Draw road segments connecting this intersection (simplified for now)
        # We'll draw global roads in RoadNetwork, here we just draw lights
        for light in self.lights.values():
            light.draw(surface)

class RoadNetwork:
    def __init__(self):
        self.intersections = []
        self.generate_grid()

    def generate_grid(self):
        start_x = (SCREEN_WIDTH - (GRID_SIZE-1)*BLOCK_SIZE) // 2
        start_y = (SCREEN_HEIGHT - (GRID_SIZE-1)*BLOCK_SIZE) // 2

        for i in range(GRID_SIZE):
            for j in range(GRID_SIZE):
                x = start_x + i * BLOCK_SIZE
                y = start_y + j * BLOCK_SIZE
                self.intersections.append(Intersection(i, j, x, y))

    def update(self):
        for intersection in self.intersections:
            intersection.update()

    def draw(self, surface):
        # Draw roads first
        for intersection in self.intersections:
            x, y = intersection.pos
            # Draw horizontal road
            pygame.draw.rect(surface, GRAY, (0, y - LANE_WIDTH, SCREEN_WIDTH, ROAD_WIDTH))
            # Draw vertical road
            pygame.draw.rect(surface, GRAY, (x - LANE_WIDTH, 0, ROAD_WIDTH, SCREEN_HEIGHT))
            
            # Draw intersection center (optional)
            pygame.draw.rect(surface, (50, 50, 50), (x - LANE_WIDTH, y - LANE_WIDTH, ROAD_WIDTH, ROAD_WIDTH))

        # Then lights
        for intersection in self.intersections:
            intersection.draw(surface)
            
    def get_clicked_intersection(self, mouse_pos):
        for intersection in self.intersections:
            ix, iy = intersection.pos
            dist = math.hypot(ix - mouse_pos[0], iy - mouse_pos[1])
            if dist < 60: # Click radius
                return intersection
        return None
