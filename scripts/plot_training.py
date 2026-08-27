"""
Regenerates the training report chart used in the README.

Requires matplotlib (not a runtime dependency of the game itself):
    pip install matplotlib

Usage:
    python scripts/plot_training.py            # run a fresh 6000-episode
                                                 # headless session and plot it
    python scripts/plot_training.py --from-log assets/training_log.json
"""

import argparse
import json
import os
import sys

sys.path.insert(
    0,
    os.path.join(os.path.dirname(__file__), "..", "breakout_rl")
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ASSETS_DIR = os.path.join(
    os.path.dirname(__file__), "..", "assets"
)


def run_experiment(episodes):

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

    from env.breakout_env import BreakoutEnv
    from rl.qlearning_agent import QLearningAgent

    env = BreakoutEnv()
    agent = QLearningAgent()

    rewards = []
    wins = []
    states_learned = []
    epsilons = []

    running_wins = 0

    for ep in range(episodes):

        state = env.reset()
        done = False
        total_reward = 0

        while not done:
            action = agent.choose_action(state)
            next_state, reward, done = env.step(action)
            agent.update(state, action, reward, next_state)
            agent.decay()
            state = next_state
            total_reward += reward

        if len(env.bricks) == 0:
            running_wins += 1

        rewards.append(total_reward)
        wins.append(running_wins)
        states_learned.append(len(agent.q))
        epsilons.append(agent.epsilon)

        if ep % 500 == 0:
            print(ep, round(total_reward, 2), "wins:", running_wins)

    return {
        "rewards": rewards,
        "wins": wins,
        "states_learned": states_learned,
        "epsilons": epsilons,
        "episodes": episodes,
    }


def moving_average(values, window=100):

    values = np.array(values, dtype=float)

    if len(values) < window:
        return values

    kernel = np.ones(window) / window

    return np.convolve(values, kernel, mode="valid")


def plot(log, out_path):

    episodes = log["episodes"]
    rewards = log["rewards"]
    wins = log["wins"]
    states_learned = log["states_learned"]
    epsilons = log["epsilons"]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle(
        f"Tabular Q-Learning on Breakout — {episodes} episodes",
        fontsize=14
    )

    ax = axes[0, 0]
    ax.plot(rewards, alpha=0.25, linewidth=0.5, color="#4C72B0")
    smoothed = moving_average(rewards, 100)
    ax.plot(
        range(len(rewards) - len(smoothed), len(rewards)),
        smoothed,
        color="#C44E52",
        linewidth=1.8
    )
    ax.set_title("Episode reward (raw + 100-ep moving average)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Reward")

    ax = axes[0, 1]
    ax.plot(wins, color="#55A868")
    ax.set_title("Cumulative wins (level cleared)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total wins")

    ax = axes[1, 0]
    ax.plot(states_learned, color="#8172B2")
    ax.axhline(1000, color="gray", linestyle="--", linewidth=1)
    ax.text(
        len(states_learned) * 0.02, 1020,
        "theoretical max (1,000 canonical states)",
        fontsize=8, color="gray"
    )
    ax.set_title("Distinct canonical states visited")
    ax.set_xlabel("Episode")
    ax.set_ylabel("|Q-table|")

    ax = axes[1, 1]
    ax.plot(epsilons, color="#CCB974")
    ax.set_title("Epsilon (exploration rate)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("epsilon")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=140)
    print("Saved", out_path)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--from-log", default=None)
    parser.add_argument("--episodes", type=int, default=6000)
    args = parser.parse_args()

    os.makedirs(ASSETS_DIR, exist_ok=True)

    if args.from_log:
        with open(args.from_log) as f:
            log = json.load(f)
    else:
        log = run_experiment(args.episodes)
        with open(
            os.path.join(ASSETS_DIR, "training_log.json"), "w"
        ) as f:
            json.dump(log, f)

    plot(log, os.path.join(ASSETS_DIR, "training_curves.png"))
