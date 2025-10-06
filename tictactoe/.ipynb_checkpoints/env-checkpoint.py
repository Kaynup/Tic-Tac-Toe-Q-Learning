import numpy as np

class TicTacToe:
    def __init__(self):
        self.reset()

    def reset(self):
        self.board = np.zeros(9, dtype=int)
        self.current_player = 1  # 1 = X; -1 = O
        self.done = False
        self.winner = None
        return self._get_state()

    def _get_state(self):
        return tuple(self.board.tolist())

    def available_actions(self):
        return [i for i, v in enumerate(self.board) if v==0]

    def step(self, action):
        if self.done:
            raise ValueError("Step after game ended")

        self.board[action] = self.current_player
        reward, self.done, self.winner = self._check_status()
        info = {'winner': self.winner}
        self.current_player *= -1
        return self._get_state(), reward, self.done, info

    def _check_status(self):
        board = self.board.reshape(3, 3)
        lines = [board[i, :] for i in range(3)] + [board[:, j] for j in range (3)]
        lines += [np.diag(board), np.diag(np.fliplr(board))]
        for line in lines:
            s = np.sum(line)
            if s == 3:
                return 1.0, True, 1
            elif s == -3:
                return -1.0, True, -1
        if 0 not in self.board:
            return 0.0, True, 0
        return 0.0, False, None

    def render(self):
        """Render the Tic-Tac-Toe board with indexed empty cells (for human play)."""
        symbols = {1: "X", -1: "O"}
        board = self.board.reshape(3, 3)
    
        print("\nCurrent Board (positions):")
        print("------------------")
        for i in range(3):
            row = []
            for j in range(3):
                idx = i * 3 + j
                val = self.board[idx]
                if val == 0:
                    row.append(f" {idx:^3} ")  # center-aligned index
                else:
                    row.append(f"  {symbols[val]}  ")
            print("|".join(row))
            if i < 2:
                print("-----+-----+-----")
        print("------------------\n")