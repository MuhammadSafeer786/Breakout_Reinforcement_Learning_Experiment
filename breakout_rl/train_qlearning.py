from env.breakout_env import BreakoutEnv
from rl.qlearning_agent import QLearningAgent

env = BreakoutEnv()
agent = QLearningAgent()

EPISODES = 10000

for episode in range(EPISODES):

    state = env.reset()

    done = False

    total_reward = 0

    while not done:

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

        state = next_state

        total_reward += reward

    agent.decay()

    print(
        episode,
        total_reward
    )