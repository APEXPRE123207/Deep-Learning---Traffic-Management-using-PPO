import pygame
from settings import *

class TrafficLight(pygame.sprite.Sprite):
    def __init__(self, x, y, orientation):
        super().__init__()
        self.pos = (x, y)
        self.orientation = orientation # 'N', 'S', 'E', 'W' facing
        self.state = 'RED' # Initial state
        self.timer = 0
        self.has_priority_flag = False
        
        # Determine strict position for drawing relative to intersection center
        offset = 30
        if orientation == 'N': self.rect_pos = (x - offset, y - offset)
        elif orientation == 'S': self.rect_pos = (x + offset, y + offset)
        elif orientation == 'E': self.rect_pos = (x + offset, y - offset)
        elif orientation == 'W': self.rect_pos = (x - offset, y + offset)
        else: self.rect_pos = (x, y)

    def switch_to(self, new_state):
        self.state = new_state
        self.timer = 0

    def update(self):
        self.timer += 1
        # Auto-switch logic could go here if not controlled by player
        pass

    def trigger_priority_alert(self, active):
        self.has_priority_flag = active

    def draw(self, surface):
        color = RED
        if self.state == 'GREEN': color = GREEN
        elif self.state == 'YELLOW': color = YELLOW
        
        # Draw Light Box
        pygame.draw.circle(surface, color, self.rect_pos, 10)
        
        # Draw Priority Flag
        if self.has_priority_flag:
            pygame.draw.rect(surface, (255, 255, 0), (self.rect_pos[0]-12, self.rect_pos[1]-12, 24, 24), 2)
