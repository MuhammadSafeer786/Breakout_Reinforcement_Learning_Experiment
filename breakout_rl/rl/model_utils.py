import pickle
import os

MODEL_FILE = "qlearning.pkl"


def save_model(agent):

    data = {

        "q": agent.q,

        "visits": agent.visits,

        "epsilon": agent.epsilon,

        "episodes": agent.episodes,

        "wins": agent.total_wins,
    }

    with open(
        MODEL_FILE,
        "wb"
    ) as f:

        pickle.dump(data, f)


def load_model(agent):

    if not os.path.exists(
        MODEL_FILE
    ):
        return

    with open(
        MODEL_FILE,
        "rb"
    ) as f:

        data = pickle.load(f)

    agent.q = data["q"]

    agent.visits = data.get("visits", {})

    agent.epsilon = data["epsilon"]

    agent.episodes = data["episodes"]

    agent.total_wins = data["wins"]

    print(
        f"Loaded "
        f"{agent.episodes}"
        f" episodes."
    )
