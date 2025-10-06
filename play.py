import argparse
from tictactoe.env import TicTacToe
from tictactoe.agent import QLearningAgent
from tictactoe.utils import load_q_table, evaluate

def play_game(level, q_table_path=None, eval_games=200):
    env = TicTacToe()
    agent = QLearningAgent()
    if q_table_path:
        load_q_table(agent, q_table_path)

    # Set exploration based on difficulty
    level_eps = {"easy": 0.5, "medium": 0.1, "hard": 0.01}
    agent.epsilon = level_eps.get(level, 0.01)

    print(f"Playing against agent at '{level}' level")
    if q_table_path:
        # Show initial performance stats
        w,d,l = evaluate(agent, TicTacToe(), games=eval_games)
        print(f"Initial agent evaluation over {eval_games} games: Win={w:.3f}, Draw={d:.3f}, Loss={l:.3f}\n")

    state = env.reset()
    while not env.done:
        env.render()
        if env.current_player == 1:
            action = agent.select_action(state, env.available_actions())
            print(f"\nAgent chooses: {action}")
        else:
            valid_moves = env.available_actions()
            while True:
                try:
                    action = int(input(f"\nYour move {valid_moves}: "))
                    if action in valid_moves:
                        break
                    else:
                        print("Invalid move! Choose from available positions.")
                except ValueError:
                    print("Please enter a valid integer.")

        state, reward, done, info = env.step(action)

    env.render()
    if info["winner"] == 1:
        print("\nAgent wins!")
    elif info["winner"] == -1:
        print("\nYou win!")
    else:
        print("\nDraw!")

    # Show updated evaluation stats after game
    if q_table_path:
        w,d,l = evaluate(agent, TicTacToe(), games=eval_games)
        print(f"\nAgent evaluation after this game over {eval_games} games: Win={w:.3f}, Draw={d:.3f}, Loss={l:.3f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", type=str, default="hard")
    parser.add_argument("--load", type=str, default=None)
    parser.add_argument("--eval_games", type=int, default=200)
    args = parser.parse_args()
    play_game(args.level, args.load, args.eval_games)
