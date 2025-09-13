# tests/test_rl_agent.py

from src import rl_agent as rl


def test_rl_agent_train():
    prices = [10,20,30]
    booking_probs = {10:0.9, 20:0.5, 30:0.2}
    agent = rl.RLAgent(prices)
    agent.train(booking_probs, n_episodes=50)
    optimal_price = agent.get_optimal_price()
    assert optimal_price in prices
