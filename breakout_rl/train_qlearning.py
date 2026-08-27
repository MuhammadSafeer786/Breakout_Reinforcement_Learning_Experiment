import pygame

from env.breakout_env import BreakoutEnv

from rl.qlearning_agent import (
    QLearningAgent
)

from rl.model_utils import (
    save_model,
    load_model
)

from config import *

pygame.init()

screen = pygame.display.set_mode(
    (WIDTH, HEIGHT)
)

pygame.display.set_caption(
    "Q-Learning Training (fast)"
)

font = pygame.font.SysFont(
    None,
    28
)

env = BreakoutEnv()

agent = QLearningAgent()

saved_epsilon = agent.epsilon
evaluation_mode = False

load_model(agent)

SAVE_INTERVAL = 50

# Only draw a frame every N steps instead of every step,
# so training runs far faster than real-time while the
# window stays open and controls stay live.
RENDER_INTERVAL = 15

running = True

episode = 0
step_counter = 0

while running:

    state = env.reset()

    episode_reward = 0

    done = False

    while not done and running:

        for event in pygame.event.get():

            if event.type == pygame.QUIT:

                running = False

            elif event.type == pygame.KEYDOWN:

                # Save model immediately
                if event.key == pygame.K_s:

                    save_model(agent)

                    print("Model saved.")

                # Reset current episode
                elif event.key == pygame.K_r:

                    state = env.reset()

                    print("Episode reset.")

                # Evaluation mode (no exploration)
                elif event.key == pygame.K_t:

                    if not evaluation_mode:

                        saved_epsilon = agent.epsilon

                        agent.epsilon = 0.0

                        evaluation_mode = True

                        print("Evaluation mode ON")

                    else:

                        agent.epsilon = saved_epsilon

                        evaluation_mode = False

                        print("Evaluation mode OFF")

                # Resume exploration
                elif event.key == pygame.K_e:

                    if agent.epsilon < 0.05:
                        agent.epsilon = 0.2

                    print(
                        f"Exploration enabled "
                        f"(epsilon={agent.epsilon})"
                    )

                # Force save and quit
                elif event.key == pygame.K_q:

                    save_model(agent)

                    running = False

                elif event.key == pygame.K_UP:

                    agent.epsilon = min(
                        1.0,
                        agent.epsilon + 0.05
                    )

                    print(
                        f"Epsilon = {agent.epsilon:.3f}"
                    )

                elif event.key == pygame.K_DOWN:

                    agent.epsilon = max(
                        0.0,
                        agent.epsilon - 0.05
                    )

                    print(
                        f"Epsilon = {agent.epsilon:.3f}"
                    )

        action = agent.choose_action(
            state
        )

        (
            next_state,
            reward,
            done
        ) = env.step(action)

        agent.update(
            state,
            action,
            reward,
            next_state
        )

        agent.decay()

        state = next_state

        episode_reward += reward

        step_counter += 1

        if step_counter % RENDER_INTERVAL == 0:

            env.render(
                screen,
                font
            )

            win_rate = 0

            if agent.episodes > 0:

                win_rate = (
                    agent.total_wins /
                    agent.episodes
                ) * 100

            info_lines = [

                f"Mode: {'EVAL' if evaluation_mode else 'TRAIN'}",

                f"Episode: {agent.episodes}",

                f"Epsilon: {agent.epsilon:.4f}",

                f"Reward: {episode_reward:.1f}",

                f"States Learned: {len(agent.q)}",

                f"Wins: {agent.total_wins}",

                f"Win Rate: {win_rate:.2f}%"
            ]

            y = 40

            for line in info_lines:

                txt = font.render(
                    line,
                    True,
                    (255,255,0)
                )

                screen.blit(
                    txt,
                    (10,y)
                )

                y += 25

            controls = [

                "S = Save",
                "R = Reset",
                "T = Toggle Eval",
                "UP = More Explore",
                "DOWN = More Exploit",
                "Q = Save & Quit"

            ]

            y = 200

            for line in controls:

                txt = font.render(
                    line,
                    True,
                    (180,180,180)
                )

                screen.blit(
                    txt,
                    (10,y)
                )

                y += 22

            pygame.display.flip()

    episode += 1

    agent.episodes += 1

    if len(env.bricks) == 0:
        agent.total_wins += 1

    print(
        episode,
        round(episode_reward, 2)
    )

    if episode % SAVE_INTERVAL == 0:

        save_model(agent)

        print(
            f"Saved at episode "
            f"{episode}"
        )

save_model(agent)

pygame.quit()
