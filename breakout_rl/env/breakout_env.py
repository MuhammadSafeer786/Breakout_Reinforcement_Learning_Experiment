import math
import random
import pygame

from config import *

class BreakoutEnv:

    def __init__(self):

        self.reset()

    def create_bricks(self):

        self.bricks = []

        start_x = (
            WIDTH -
            (COLS * BRICK_WIDTH +
             (COLS - 1) * BRICK_GAP)
        ) // 2

        for row in range(ROWS):
            for col in range(COLS):

                brick = pygame.Rect(
                    start_x + col * (BRICK_WIDTH + BRICK_GAP),
                    60 + row * (BRICK_HEIGHT + BRICK_GAP),
                    BRICK_WIDTH,
                    BRICK_HEIGHT
                )

                self.bricks.append(brick)

    def reset(self):

        self.done = False
        self.score = 0

        self.create_bricks()

        self.paddle = pygame.Rect(
            WIDTH // 2 - PADDLE_WIDTH // 2,
            HEIGHT - 50,
            PADDLE_WIDTH,
            PADDLE_HEIGHT
        )

        self.ball_x = WIDTH / 2
        self.ball_y = HEIGHT / 2

        angle = random.uniform(-45, 45)

        self.ball_dx = (
            BALL_START_SPEED *
            math.sin(math.radians(angle))
        )

        self.ball_dy = (
            -BALL_START_SPEED *
            math.cos(math.radians(angle))
        )

        return self.get_state()

    def reflect(self, x, lo, hi):

        span = hi - lo

        if span <= 0:
            return lo

        period = 2 * span

        x = (x - lo) % period

        if x > span:
            x = period - x

        return lo + x

    def predict_landing_x(self):

        target_y = self.paddle.top

        dx = self.ball_dx
        dy = self.ball_dy

        if dy == 0:
            dy = 0.01

        if dy < 0:

            # Ball moving up: predict the bounce off the
            # top wall, then travel down to target_y.

            t_to_top = (BALL_RADIUS - self.ball_y) / dy

            x_at_top = self.reflect(
                self.ball_x + dx * t_to_top,
                BALL_RADIUS,
                WIDTH - BALL_RADIUS
            )

            remaining_t = (
                (target_y - BALL_RADIUS) / abs(dy)
            )

            landing_x = x_at_top + dx * remaining_t

        else:

            t = (target_y - self.ball_y) / dy
            landing_x = self.ball_x + dx * t

        return self.reflect(
            landing_x,
            BALL_RADIUS,
            WIDTH - BALL_RADIUS
        )

    def bricks_left_bin(self):

        remaining = len(self.bricks)

        for i, upper in enumerate(BRICKS_LEFT_BUCKETS):
            if remaining <= upper:
                return i

        return len(BRICKS_LEFT_BUCKETS)

    def signed_bin(self, value, bin_size):

        magnitude = int(abs(value) // bin_size)

        return magnitude if value >= 0 else -magnitude

    def urgency_bin(self):

        # 0 = receding, 1 = approaching far, 2 = approaching mid,
        # 3 = approaching close. Collapses ball_y + dy_direction
        # into one coarse "how soon do I need to be in position" axis.

        if self.ball_dy < 0:
            return 0

        distance = max(0, self.paddle.top - self.ball_y)

        if distance < URGENCY_CLOSE:
            return 3
        elif distance < URGENCY_MID:
            return 2
        else:
            return 1

    def landing_potential(self):

        distance = abs(
            self.paddle.centerx - self.predict_landing_x()
        )

        return -distance / WIDTH

    def get_state(self):

        landing_offset = (
            self.predict_landing_x() - self.paddle.centerx
        )

        return (

            self.signed_bin(
                landing_offset,
                LANDING_OFFSET_BIN
            ),

            self.urgency_bin(),

            1 if self.ball_dx >= 0 else -1,

            self.bricks_left_bin(),
        )
    def stabilize_angle(self):

        angle = math.degrees(
            math.atan2(
                abs(self.ball_dy),
                abs(self.ball_dx)
            )
        )

        MIN_ANGLE = 15

        if angle >= MIN_ANGLE:
            return

        speed = self.speed()

        sign_x = 1 if self.ball_dx > 0 else -1
        sign_y = 1 if self.ball_dy > 0 else -1

        self.ball_dx = (
            sign_x *
            speed *
            math.cos(
                math.radians(MIN_ANGLE)
            )
        )

        self.ball_dy = (
            sign_y *
            speed *
            math.sin(
                math.radians(MIN_ANGLE)
            )
        )

    def speed(self):

        return math.sqrt(
            self.ball_dx ** 2 +
            self.ball_dy ** 2
        )

    def normalize_speed(self, target):

        speed = self.speed()

        if speed == 0:
            return

        self.ball_dx = self.ball_dx / speed * target
        self.ball_dy = self.ball_dy / speed * target

    def move_paddle(self, action):

        if action == LEFT:
            self.paddle.x -= PADDLE_SPEED

        elif action == RIGHT:
            self.paddle.x += PADDLE_SPEED

        self.paddle.x = max(
            0,
            min(WIDTH - self.paddle.width,
                self.paddle.x)
        )

    def paddle_collision(self):

        ball_rect = pygame.Rect(
            int(self.ball_x - BALL_RADIUS),
            int(self.ball_y - BALL_RADIUS),
            BALL_RADIUS * 2,
            BALL_RADIUS * 2
        )

        if not ball_rect.colliderect(
            self.paddle
        ):
            return 0

        reward = 1

        # ------------------------
        # TRUE SIDE COLLISION
        # ------------------------

        hit_left_side = (

            self.prev_x + BALL_RADIUS
            <= self.paddle.left

            and

            self.ball_dx > 0
        )

        hit_right_side = (

            self.prev_x - BALL_RADIUS
            >= self.paddle.right

            and

            self.ball_dx < 0
        )

        if hit_left_side:

            self.ball_x = (
                self.paddle.left
                - BALL_RADIUS
                - 1
            )

            self.ball_dx = -abs(
                self.ball_dx
            )

        elif hit_right_side:

            self.ball_x = (
                self.paddle.right
                + BALL_RADIUS
                + 1
            )

            self.ball_dx = abs(
                self.ball_dx
            )

        else:

            # Treat all remaining
            # collisions as top hits

            self.ball_y = (
                self.paddle.top
                - BALL_RADIUS
                - 1
            )

            self.ball_dy = -abs(
                self.ball_dy
            )

            offset = (
                self.ball_x -
                self.paddle.centerx
            ) / (
                self.paddle.width / 2
            )

            self.ball_dx += offset * 3.5

            if abs(self.ball_dx) < 1.2:

                self.ball_dx = (
                    1.2
                    if random.random() > 0.5
                    else -1.2
                )

        self.normalize_speed(
            min(
                self.speed(),
                BALL_MAX_SPEED
            )
        )

        self.stabilize_angle()

        return reward

    def brick_collision(self):

        reward = 0

        ball_rect = pygame.Rect(
            int(self.ball_x - BALL_RADIUS),
            int(self.ball_y - BALL_RADIUS),
            BALL_RADIUS * 2,
            BALL_RADIUS * 2
        )

        hit = None

        for brick in self.bricks:

            if ball_rect.colliderect(brick):
                hit = brick
                break

        if hit is None:
            return reward

        came_from_top = (
            self.prev_y + BALL_RADIUS
            <= hit.top
        )

        came_from_bottom = (
            self.prev_y - BALL_RADIUS
            >= hit.bottom
        )

        came_from_left = (
            self.prev_x + BALL_RADIUS
            <= hit.left
        )

        came_from_right = (
            self.prev_x - BALL_RADIUS
            >= hit.right
        )

        if came_from_top:

            self.ball_y = (
                hit.top -
                BALL_RADIUS -
                1
            )

            self.ball_dy = -abs(
                self.ball_dy
            )

        elif came_from_bottom:

            self.ball_y = (
                hit.bottom +
                BALL_RADIUS +
                1
            )

            self.ball_dy = abs(
                self.ball_dy
            )

        elif came_from_left:

            self.ball_x = (
                hit.left -
                BALL_RADIUS -
                1
            )

            self.ball_dx = -abs(
                self.ball_dx
            )

        elif came_from_right:

            self.ball_x = (
                hit.right +
                BALL_RADIUS +
                1
            )

            self.ball_dx = abs(
                self.ball_dx
            )

        else:

            self.ball_dy *= -1

        self.bricks.remove(hit)

        self.score += 10

        reward += 20

        destroyed = self.score // 10

        if (
            destroyed > 0 and
            destroyed % 5 == 0
        ):

            self.normalize_speed(
                min(
                    self.speed() + 0.3,
                    BALL_MAX_SPEED
                )
            )

        self.stabilize_angle()

        return reward

    def step(self, action):

        if self.done:
            raise RuntimeError(
                "Episode finished. Call reset() before step()."
            )

        reward = -0.01

        prev_potential = self.landing_potential()

        self.move_paddle(action)

        substeps = 4

        for _ in range(substeps):

            self.prev_x = self.ball_x
            self.prev_y = self.ball_y

            self.ball_x += self.ball_dx / substeps
            self.ball_y += self.ball_dy / substeps

            if self.ball_x <= BALL_RADIUS:

                self.ball_x = BALL_RADIUS
                self.ball_dx = abs(self.ball_dx)

            if self.ball_x >= WIDTH - BALL_RADIUS:

                self.ball_x = WIDTH - BALL_RADIUS
                self.ball_dx = -abs(self.ball_dx)

            if self.ball_y <= BALL_RADIUS:

                self.ball_y = BALL_RADIUS
                self.ball_dy = abs(self.ball_dy)

            reward += self.paddle_collision()
            reward += self.brick_collision()

        new_potential = self.landing_potential()

        reward += SHAPING_WEIGHT * (
            SHAPING_GAMMA * new_potential - prev_potential
        )

        if self.ball_y > HEIGHT:

            reward = -100
            self.done = True

        if len(self.bricks) == 0:

            reward = 100
            self.done = True

        return (
            self.get_state(),
            reward,
            self.done
        )

    def render(self, screen, font):

        screen.fill((20, 20, 30))

        for brick in self.bricks:

            pygame.draw.rect(
                screen,
                (220, 90, 90),
                brick,
                border_radius=4
            )

        pygame.draw.rect(
            screen,
            (80, 220, 120),
            self.paddle,
            border_radius=6
        )

        pygame.draw.circle(
            screen,
            (255, 255, 255),
            (
                int(self.ball_x),
                int(self.ball_y)
            ),
            BALL_RADIUS
        )

        txt = font.render(
            f"Score: {self.score}",
            True,
            (255,255,255)
        )

        screen.blit(txt, (10,10))