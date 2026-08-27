import random
import numpy as np

# LEFT/RIGHT swap used when a state is canonicalized to its mirror image.
ACTION_MIRROR = {0: 2, 1: 1, 2: 0}


class QLearningAgent:

    def __init__(
        self,
        alpha_min=0.05,
        gamma=0.99,
        epsilon=1.0,
        epsilon_decay=0.99995,
        epsilon_min=0.05,
        optimistic_init=5.0

    ):

        self.q = {}
        self.visits = {}

        self.alpha_min = alpha_min
        self.gamma = gamma

        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min

        self.optimistic_init = optimistic_init

        # Statistics

        self.episodes = 0
        self.total_wins = 0

    def get_q(self, state):

        if state not in self.q:

            self.q[state] = np.full(
                3, self.optimistic_init, dtype=float
            )

        return self.q[state]

    def get_visits(self, state):

        if state not in self.visits:

            self.visits[state] = np.zeros(3, dtype=int)

        return self.visits[state]

    def canonicalize(self, state):

        offset_bin, urgency_bin, dx_direction, bricks_bin = state

        if offset_bin < 0:

            return (
                (-offset_bin, urgency_bin, -dx_direction, bricks_bin),
                True
            )

        return state, False

    def choose_action(self, state):

        if random.random() < self.epsilon:
            return random.randint(0, 2)

        canonical_state, mirrored = self.canonicalize(state)

        action = int(np.argmax(self.get_q(canonical_state)))

        if mirrored:
            action = ACTION_MIRROR[action]

        return action

    def update(
        self,
        state,
        action,
        reward,
        next_state
    ):

        canonical_state, mirrored = self.canonicalize(state)

        canonical_action = (
            ACTION_MIRROR[action] if mirrored else action
        )

        canonical_next_state, _ = self.canonicalize(next_state)

        q_values = self.get_q(canonical_state)
        visits = self.get_visits(canonical_state)

        visits[canonical_action] += 1

        alpha = max(
            self.alpha_min,
            1.0 / visits[canonical_action]
        )

        next_q = np.max(
            self.get_q(canonical_next_state)
        )

        q_values[canonical_action] += alpha * (
            reward +
            self.gamma * next_q -
            q_values[canonical_action]
        )

    def decay(self):

        self.epsilon = max(
            self.epsilon_min,
            self.epsilon * self.epsilon_decay
        )
