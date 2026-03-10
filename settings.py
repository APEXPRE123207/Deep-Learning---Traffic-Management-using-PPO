import pygame

# Screen
SCREEN_WIDTH  = 800
SCREEN_HEIGHT = 800
FPS           = 60

# ── Base colours ──────────────────────────────────────────────────────────────
WHITE  = (255, 255, 255)
BLACK  = (0,   0,   0)
GRAY   = (100, 100, 100)
RED    = (200, 0,   0)
GREEN  = (0,   200, 0)
YELLOW = (200, 200, 0)
BLUE   = (0,   0,   200)

# ── Road palette ──────────────────────────────────────────────────────────────
ROAD_BG      = (22,  22,  26)   # very dark background / grass
ASPHALT      = (52,  52,  58)   # road surface
ASPHALT_DARK = (40,  40,  45)   # intersection box
SIDEWALK     = (72,  68,  62)   # pavement / curb strip
LANE_MARK    = (210, 195, 110)  # dashed yellow centre line
EDGE_MARK    = (220, 220, 220)  # white edge line
CROSSWALK    = (200, 200, 200)  # crosswalk stripe

# ── Vehicle colours ───────────────────────────────────────────────────────────
# Pool of normal car colours (random per spawn)
CAR_COLORS = [
    (70,  130, 180),   # steel blue
    (95,  158, 160),   # cadet blue
    (143, 188, 143),   # sea green
    (218, 165,  32),   # goldenrod
    (147, 112, 219),   # medium purple
    (188,  94,  94),   # dusty red
    (180, 180,  90),   # olive
]
COLOR_AMBULANCE        = (240, 240, 240)  # white body
COLOR_AMBULANCE_CROSS  = (220,  30,  30)  # red cross
COLOR_AMBULANCE_LIGHT  = (30,   80, 220)  # blue siren tint

# ── Grid ──────────────────────────────────────────────────────────────────────
GRID_SIZE  = 2          # 2×2 intersections
LANE_WIDTH = 40         # one-way lane width (px)
ROAD_WIDTH = LANE_WIDTH * 2   # bidirectional road = 2 lanes
BLOCK_SIZE = 250        # centre-to-centre distance (px)

# ── Physics ───────────────────────────────────────────────────────────────────
SPEED_STANDARD  = 2.0
SPEED_AMBULANCE = 3.5
ACCELERATION    = 0.12
DECELERATION    = 0.25
BRAKE_START     = 90    # px from intersection centre to begin braking
BRAKE_STOP      = 45    # px from intersection centre to fully stop

# ── Spawning ─────────────────────────────────────────────────────────────────
SPAWN_RATE      = 0.004   # chance per frame per lane  (was 0.01 – much lower)
AMBULANCE_CHANCE = 0.04   # fraction of spawned vehicles that are ambulances

# ── Traffic Light ─────────────────────────────────────────────────────────────
YELLOW_DURATION      = 120   # frames (~2 s at 60 fps)
ALL_RED_DURATION     = 40    # frames (~0.65 s) – clearance between phases
DEFAULT_GREEN_DURATION = 600

# ── Scoring / game-over ───────────────────────────────────────────────────────
PENALTY_WAIT_STANDARD  = 1
PENALTY_WAIT_AMBULANCE = 10
GAME_OVER_THRESHOLD    = 100   # avg wait time (s) that ends the episode
