import torch
from agent_DQN import DQNAgent
from environment import GridEnvironment
import numpy as np


def check_q_values():
    env = GridEnvironment(
        width=10, height=10
    )  # Obstacles don't affect Q-value query logic
    agent = DQNAgent(state_dim=2, n_actions=4, hidden_dims=[128, 128])
    agent.load("checkpoints/dqn_obstacles.pth")

    target_pos = (1, 4)
    q_values = agent.get_q_values(target_pos)

    print(f"\nPosition: {target_pos}")
    print(f"Action Names: {env.ACTION_NAMES}")
    print(f"Q-values: {q_values}")

    best_action_idx = np.argmax(q_values)
    print(f"Best Action: {env.ACTION_NAMES[best_action_idx]}")

    # Check surrounding cells
    print("\nSurrounding paths:")
    for action_idx, action_name in enumerate(env.ACTION_NAMES):
        print(f"Action: {action_name}, Q-value: {q_values[action_idx]:.4f}")


if __name__ == "__main__":
    check_q_values()
