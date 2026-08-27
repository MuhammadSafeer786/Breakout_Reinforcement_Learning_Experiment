import pygame

from env.breakout_env import BreakoutEnv
from config import *

pygame.init()

screen = pygame.display.set_mode(
    (WIDTH, HEIGHT)
)

clock = pygame.time.Clock()

font = pygame.font.SysFont(None, 36)

env = BreakoutEnv()

running = True

while running:

    clock.tick(FPS)

    for event in pygame.event.get():

        if event.type == pygame.QUIT:
            running = False

        if event.type == pygame.KEYDOWN:

            if event.key == pygame.K_r:
                env.reset()

    keys = pygame.key.get_pressed()

    action = STAY

    if keys[pygame.K_LEFT]:
        action = LEFT

    elif keys[pygame.K_RIGHT]:
        action = RIGHT

    _, _, done = env.step(action)

    env.render(screen, font)

    pygame.display.flip()

    if done:

        waiting = True

        while waiting:

            for event in pygame.event.get():

                if event.type == pygame.QUIT:

                    running = False
                    waiting = False

                elif (
                    event.type ==
                    pygame.KEYDOWN
                ):

                    if event.key == pygame.K_r:

                        env.reset()
                        waiting = False

            text = font.render(
                "Press R To Restart",
                True,
                (255, 255, 0)
            )

            screen.blit(
                text,
                (
                    WIDTH//2 -
                    text.get_width()//2,
                    HEIGHT//2
                )
            )

            pygame.display.flip()

pygame.quit()