import numpy as np
from collections import defaultdict

class QLearningAgent:
    def __init__(self, lr=0.2, gamma=0.95, epsilon=1.0, epsilon_min=0.02, epsilon_decay=0.99998):
        self.q = defaultdict(lambda: np.zeros(9))
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

    def select_action(self, state, available_actions):
        if np.random.rand() < self.epsilon:
            return np.random.choice(available_actions)
        q_values = self.q[state]
        return max(available_actions, key=lambda a: q_values[a])

    def update(self, state, action, reward, next_state, next_available, done):
        q_sa = self.q[state][action]
        if done:
            target = reward
        else:
            target = reward + self.gamma * max([self.q[next_state][a] for a in next_available])
        self.q[state][action] += self.lr * (target - q_sa)
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)