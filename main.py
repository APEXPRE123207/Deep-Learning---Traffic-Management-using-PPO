import pygame
from settings import *
from simulation_manager import SimulationManager

def main():
    pygame.init()
    screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
    pygame.display.set_caption("Traffic Control Simulator - Phase 1")
    
    sim = SimulationManager()
    
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            sim.handle_input(event)
            
        sim.update()
        sim.draw(screen)
        
        pygame.display.flip()
        sim.clock.tick(FPS)

    pygame.quit()

if __name__ == "__main__":
    main()
