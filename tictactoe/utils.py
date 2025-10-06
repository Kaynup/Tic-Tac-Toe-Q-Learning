import numpy as np
import random
import pickle
import matplotlib.pyplot as plt

def set_seed(seed=42):
    np.random.seed(seed)
    random.seed(seed)

def evaluate(agent, env, games=1000):
    wins = draws = losses = 0
    old_eps = agent.epsilon
    agent.epsilon = 0.01
    for _ in range(games):
        state = env.reset()
        done = False
        while not done:
            if env.current_player == 1:
                action = agent.select_action(state, env.available_actions())
            else:
                action = random.choice(env.available_actions())
            state, reward, done, info = env.step(action)
            if done:
                if info["winner"] == 1:
                    wins += 1
                elif info["winner"] == -1:
                    losses += 1
                else:
                    draws += 1
                break
    agent.epsilon = old_eps
    total = games
    return wins/total, draws/total, losses/total

def save_q_table(agent, filename="q_table.pkl"):
    with open(filename, "wb") as f:
        pickle.dump(dict(agent.q), f)

def load_q_table(agent, filename="q_table.pkl"):
    with open(filename, "rb") as f:
        q_dict = pickle.load(f)
    agent.q.update(q_dict)

def plot_training(stats, save_path=None):
    """
    stats: list of tuples (episode, win, draw, loss)
    """
    episodes = [s[0] for s in stats]
    wins = [s[1] for s in stats]
    draws = [s[2] for s in stats]
    losses = [s[3] for s in stats]

    plt.figure(figsize=(8,5))
    plt.plot(episodes, wins, label="Win", color="green")
    plt.plot(episodes, draws, label="Draw", color="orange")
    plt.plot(episodes, losses, label="Loss", color="red")
    plt.xlabel("Episodes")
    plt.ylabel("Rate")
    plt.title("Training Progress")
    plt.ylim(0,1)
    plt.grid(True)
    plt.legend()
    if save_path:
        plt.savefig(save_path)
    plt.show()
