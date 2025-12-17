import numpy as np
import torch
from environment import GridEnvironment
from agent_DQN import DQNAgent


def get_combined_state(env, pos=None):
    if pos is None:
        pos = env.agent_pos

    local_grid = env.get_local_grid(pos, view_size=5)

    dy = (env.goal[0] - pos[0]) / env.height
    dx = (env.goal[1] - pos[1]) / env.width

    goal_vec = np.array([dy, dx], dtype=np.float32)

    # Add last action to state (one-hot encoding)
    last_action_vec = np.zeros(4, dtype=np.float32)
    if env.last_action is not None:
        last_action_vec[env.last_action] = 1.0

    return np.concatenate((local_grid, goal_vec, last_action_vec))


def verify_model():
    print("=" * 70)
    print("验证 DQN 模型 (Full Grid 5x5 View + Momentum)")
    print("=" * 70)

    width = 10
    height = 10
    env = GridEnvironment(width=width, height=height)

    # Updated state dim is 31
    state_dim = 31
    save_path = "checkpoints/dqn_random_obstacles.pth"

    agent = DQNAgent(
        state_dim=state_dim, n_actions=4, hidden_dims=[128, 64], use_one_hot=False
    )

    try:
        agent.load(save_path)
    except FileNotFoundError:
        print(f"Error: Checkpoint file {save_path} not found.")
        return

    num_episodes = 5
    solved_count = 0

    for i in range(num_episodes):
        print(f"\n测试地图 {i+1}:")
        env.generate_random_obstacles(density=0.2)
        state_pos = env.reset()
        env.render()

        state = get_combined_state(env, state_pos)
        path = [state_pos]

        # Max steps to avoid infinite loops
        max_steps = 100

        for step in range(max_steps):
            valid_actions = env.get_valid_actions()
            action = agent.choose_action(
                state, valid_actions=valid_actions, training=False
            )
            next_pos, reward, done, info = env.step(action)
            next_state = get_combined_state(env, next_pos)

            arrow = env.ACTION_NAMES[action]
            print(f"[{arrow}] -> {next_pos}", end=" ")
            path.append(next_pos)

            if done:
                print(f"\n到达终点！总步数: {step + 1}")
                solved_count += 1
                break

            state = next_state

        else:
            print(f"\n未能在 {max_steps} 步内到达终点。")

        print("\n最终路径:")
        env.render(path=path)
        print("-" * 50)

    print(f"\n验证完成: {solved_count}/{num_episodes} 成功")


if __name__ == "__main__":
    verify_model()
