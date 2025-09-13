import numpy as np

class RLAgent:
    """
    Simple Q-learning RL Agent for dynamic pricing
    """
    def __init__(self, price_levels, learning_rate=0.1, discount_factor=0.95):
        self.price_levels = price_levels
        self.lr = learning_rate
        self.gamma = discount_factor
        self.q_table = {p: 0.0 for p in price_levels}

    def train(self, booking_probs, n_episodes=500):
        """
        Train agent using Q-learning
        :param booking_probs: dict {price: probability_of_booking}
        :param n_episodes: number of training iterations
        """
        for _ in range(n_episodes):
            for price in self.price_levels:
                reward = price * booking_probs.get(price, 0)
                self.q_table[price] = self.q_table[price] + self.lr * (reward - self.q_table[price])

    def get_optimal_price(self):
        """Return price with highest expected reward"""
        return max(self.q_table, key=self.q_table.get)
