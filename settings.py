import pygame

# Screen settings
SCREEN_WIDTH = 800
SCREEN_HEIGHT = 800
FPS = 60

# Colors
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GRAY = (100, 100, 100)
RED = (200, 0, 0)
GREEN = (0, 200, 0)
YELLOW = (200, 200, 0)
BLUE = (0, 0, 200)

# Colors for Vehicles
COLOR_STANDARD = BLUE
COLOR_AMBULANCE = (255, 50, 50)  # Bright Red
COLOR_AMBULANCE_STRIPE = WHITE

# Grid Settings
GRID_SIZE = 2 # 2x2 grid
LANE_WIDTH = 40
ROAD_WIDTH = LANE_WIDTH * 2 # Bidirectional
BLOCK_SIZE = 250 # Distance between intersections (visual)

# Physics
SPEED_STANDARD = 2
SPEED_AMBULANCE = 3.5
STOP_DISTANCE = 15 # Distance to keep behind car/light
ACCELERATION = 0.1
DECELERATION = 0.2

# Simulation
SPAWN_RATE = 0.01 # Chance per frame per lane
AMBULANCE_CHANCE = 0.05 # Chance that a spawned vehicle is an ambulance

# Traffic Light
YELLOW_DURATION = 120 # Frames (approx 2 seconds at 60 FPS)
DEFAULT_GREEN_DURATION = 600 # Auto switch fallback (optional)

# Scoring
PENALTY_WAIT_STANDARD = 1
PENALTY_WAIT_AMBULANCE = 10
GAME_OVER_THRESHOLD = 200 # Average wait time

