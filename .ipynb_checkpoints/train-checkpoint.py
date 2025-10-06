import argparse
import numpy as np
from tictactoe.env import TicTacToe
from tictactoe.agent import QLearningAgent
from tictactoe.utils import evaluate, save_q_table, load_q_table, set_seed, plot_training

def train_agent(episodes, save_path, plot_path=None):
    env = TicTacToe()
    agent = QLearningAgent()
    set_seed()
    stats = []

    for ep in range(1, episodes + 1):
        state = env.reset()
        done = False

        while not done:
            # Agent move
            available = env.available_actions()
            action = agent.select_action(state, available)
            next_state, reward, done, info = env.step(action)

            if done:
                agent.update(state, action, reward, next_state, [], done)
                break

            # Opponent (random)
            opp_action = np.random.choice(env.available_actions())
            next_state2, reward2, done2, info2 = env.step(opp_action)

            next_avail = env.available_actions()
            agent.update(state, action, reward2, next_state2, next_avail, done2)
            state = next_state2
            done = done2

        # Periodic evaluation
        if ep % 5000 == 0 or ep == 1:
            w, d, l = evaluate(agent, TicTacToe(), games=200)
            stats.append((ep, w, d, l))
            print(f"Episode {ep}: win={w:.3f}, draw={d:.3f}, loss={l:.3f}, eps={agent.epsilon:.4f}")

    save_q_table(agent, save_path)
    print(f"Q-table saved to {save_path}")

    if plot_path:
        plot_training(stats, save_path=plot_path)
        print(f"Training plot saved to {plot_path}")


def eval_agent(load_path, games=10000):
    """Evaluate a trained agent over many games."""
    env = TicTacToe()
    agent = QLearningAgent()
    load_q_table(agent, load_path)

    print(f"Evaluating agent from {load_path} over {games} games...")
    w, d, l = evaluate(agent, env, games=games)

    print("\n===== Evaluation Results =====")
    print(f"Win rate :  {w:.3f}")
    print(f"Draw rate:  {d:.3f}")
    print(f"Loss rate:  {l:.3f}")
    print("==============================\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train or evaluate Q-Learning agent on Tic-Tac-Toe.")
    parser.add_argument("--episodes", type=int, default=50000, help="Number of training episodes.")
    parser.add_argument("--save", type=str, default="q_table.pkl", help="File to save Q-table.")
    parser.add_argument("--plot", type=str, default=None, help="Path to save training plot.")
    parser.add_argument("--eval", action="store_true", help="Run in evaluation-only mode.")
    parser.add_argument("--load", type=str, default=None, help="Load Q-table for evaluation.")
    parser.add_argument("--games", type=int, default=10000, help="Number of evaluation games.")
    args = parser.parse_args()

    if args.eval:
        if not args.load:
            raise ValueError("Please specify --load <q_table.pkl> when using --eval mode.")
        eval_agent(args.load, args.games)
    else:
        train_agent(args.episodes, args.save, args.plot)
