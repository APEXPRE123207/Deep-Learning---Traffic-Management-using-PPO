import pygame
import math
from settings import *

class Vehicle(pygame.sprite.Sprite):
    def __init__(self, x, y, direction, is_ambulance=False):
        super().__init__()
        self.original_image = pygame.Surface((20, 30))
        self.is_ambulance = is_ambulance
        self.color = COLOR_AMBULANCE if is_ambulance else COLOR_STANDARD
        self.original_image.fill(self.color)
        
        if self.is_ambulance:
            # Draw a stripe for ambulance
            pygame.draw.rect(self.original_image, COLOR_AMBULANCE_STRIPE, (5, 0, 10, 30))
            
        self.image = self.original_image
        self.rect = self.image.get_rect()
        self.rect.center = (x, y)
        
        self.pos = pygame.math.Vector2(x, y)
        self.direction = pygame.math.Vector2(direction).normalize() if direction != (0,0) else pygame.math.Vector2(1,0)
        self.speed = 0
        self.max_speed = SPEED_AMBULANCE if is_ambulance else SPEED_STANDARD
        self.waiting_time = 0
        self.spawn_time = pygame.time.get_ticks()
        self.stopped = False

        # Rotate based on direction
        angle = math.degrees(math.atan2(-direction[1], direction[0])) - 90
        self.image = pygame.transform.rotate(self.original_image, angle)
        self.rect = self.image.get_rect(center=self.rect.center)

    def move(self, vehicles_ahead, traffic_light_state, distance_to_light):
        # Default behavior: Accelerate to max speed
        target_speed = self.max_speed
        
        # Check collision with vehicle ahead
        if vehicles_ahead:
            dist = vehicles_ahead.pos.distance_to(self.pos)
            if dist < 40: # Too close
                target_speed = 0
            elif dist < 80: # Slow down
                target_speed = min(target_speed, vehicles_ahead.speed)

        # Check traffic light
        if distance_to_light < 50 and distance_to_light > 0: # Approaching light
             if traffic_light_state in ['RED', 'YELLOW']:
                 target_speed = 0

        # Apply physics
        if self.speed < target_speed:
            self.speed += ACCELERATION
        elif self.speed > target_speed:
            self.speed -= DECELERATION
            if self.speed < 0: self.speed = 0

        # Move
        self.pos += self.direction * self.speed
        self.rect.center = self.pos
        
        # Update wait time
        if self.speed < 0.1:
            self.waiting_time += 1/FPS
            self.stopped = True
        else:
            self.stopped = False

    def draw(self, surface):
        surface.blit(self.image, self.rect)
