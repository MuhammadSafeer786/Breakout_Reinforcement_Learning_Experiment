import random
import numpy as np

class QLearningAgent:

    def __init__(
        self,
        alpha=0.1,
        gamma=0.99,
        epsilon=1.0,
        epsilon_decay=0.9998,
        epsilon_min=0.05

    ):

        self.q = {}

        self.alpha = alpha
        self.gamma = gamma

        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        # Statistics

        self.episodes = 0
        self.total_wins = 0

    def get_q(self, state):

        if state not in self.q:

            self.q[state] = np.zeros(3)

        return self.q[state]

    def choose_action(self, state):

        if random.random() < self.epsilon:
            return random.randint(0, 2)

        return np.argmax(self.get_q(state))

    def update(
        self,
        state,
        action,
        reward,
        next_state
    ):

        q_values = self.get_q(state)

        next_q = np.max(
            self.get_q(next_state)
        )

        q_values[action] += self.alpha * (
            reward +
            self.gamma * next_q -
            q_values[action]
        )

    def decay(self):

        self.epsilon = max(
            self.epsilon_min,
            self.epsilon * self.epsilon_decay
        )