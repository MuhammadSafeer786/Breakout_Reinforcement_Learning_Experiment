WIDTH = 800
HEIGHT = 600
FPS = 60

PADDLE_WIDTH = 100
PADDLE_HEIGHT = 15
PADDLE_SPEED = 8

BALL_RADIUS = 10

BALL_START_SPEED = 5.0
BALL_MAX_SPEED = 12.0

ROWS = 5
COLS = 10

BRICK_WIDTH = 70
BRICK_HEIGHT = 25
BRICK_GAP = 5

# State discretization
LANDING_OFFSET_BIN = 30

# urgency_bin distance thresholds (pixels from paddle, ball approaching)
URGENCY_CLOSE = 150
URGENCY_MID = 350

# bricks_left_bin bucket edges (upper bound of each bucket)
BRICKS_LEFT_BUCKETS = [10, 20, 30, 40]

# Potential-based reward shaping (rewards paddle motion toward the
# predicted landing zone); SHAPING_GAMMA should match the agent's gamma.
SHAPING_GAMMA = 0.99
SHAPING_WEIGHT = 5.0

LEFT = 0
STAY = 1
RIGHT = 2

ACTIONS = [LEFT, STAY, RIGHT]