import numpy as np
import random
from collections import deque
from typing import Tuple, List, Optional, Dict

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F


class QNetwork(nn.Module):
    def __init__(
        self, state_dim: int, action_dim: int, hidden_dims: List[int] = [64, 64]
    ):
        super(QNetwork, self).__init__()

        # Feature extraction layers
        layers = []
        prev_dim = state_dim
        for hidden_dim in hidden_dims[
            :-1
        ]:  # Use all but the last hidden dim for shared features
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            prev_dim = hidden_dim

        self.feature_layer = nn.Sequential(*layers)

        last_hidden_dim = hidden_dims[-1]

        # Value stream
        self.value_stream = nn.Sequential(
            nn.Linear(prev_dim, last_hidden_dim),
            nn.ReLU(),
            nn.Linear(last_hidden_dim, 1),
        )

        # Advantage stream
        self.advantage_stream = nn.Sequential(
            nn.Linear(prev_dim, last_hidden_dim),
            nn.ReLU(),
            nn.Linear(last_hidden_dim, action_dim),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        features = self.feature_layer(state)

        values = self.value_stream(features)
        advantages = self.advantage_stream(features)

        # Q(s,a) = V(s) + (A(s,a) - mean(A(s,a)))
        q_values = values + (advantages - advantages.mean(dim=1, keepdim=True))

        return q_values


class ReplayBuffer:
    def __init__(self, capacity: int = 10000):
        self.buffer = deque(maxlen=capacity)

    def push(
        self,
        state: Tuple[int, int],
        action: int,
        reward: float,
        next_state: Tuple[int, int],
        done: bool,
    ):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int) -> Tuple:
        batch = random.sample(self.buffer, batch_size)

        states, actions, rewards, next_states, dones = zip(*batch)

        return states, actions, rewards, next_states, dones

    def __len__(self) -> int:
        return len(self.buffer)


class DQNAgent:
    def __init__(
        self,
        state_dim: int,
        n_actions: int,
        hidden_dims: List[int] = [64, 64],
        learning_rate: float = 0.001,
        discount_factor: float = 0.99,
        epsilon: float = 1.0,
        epsilon_min: float = 0.01,
        epsilon_decay: float = 0.995,
        buffer_size: int = 10000,
        batch_size: int = 64,
        target_update_freq: int = 10,
        device: str = None,
        grid_size: Tuple[int, int] = (50, 50),
        use_one_hot: bool = False,
    ):
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.grid_height, self.grid_width = grid_size
        self.use_one_hot = use_one_hot

        if self.use_one_hot:
            self.state_dim = self.grid_height * self.grid_width
        else:
            self.state_dim = state_dim

        self.n_actions = n_actions
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq

        self.q_network = QNetwork(self.state_dim, n_actions, hidden_dims).to(
            self.device
        )

        self.target_network = QNetwork(self.state_dim, n_actions, hidden_dims).to(
            self.device
        )
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()

        self.optimizer = optim.Adam(self.q_network.parameters(), lr=learning_rate)

        self.replay_buffer = ReplayBuffer(buffer_size)

        self.training_stats = {
            "episodes": 0,
            "total_steps": 0,
            "episode_rewards": [],
            "episode_steps": [],
            "losses": [],
        }

        self.learn_step_counter = 0

    def state_to_tensor(self, state) -> torch.Tensor:
        if isinstance(state, torch.Tensor):
            return state.to(self.device)

        if isinstance(state, np.ndarray):
            return torch.from_numpy(state).float().unsqueeze(0).to(self.device)

        if isinstance(state, list) and len(state) == self.state_dim:
            return torch.FloatTensor(state).unsqueeze(0).to(self.device)

        if self.use_one_hot:
            if isinstance(state, tuple) and len(state) == 2:
                idx = state[0] * self.grid_width + state[1]
                one_hot = np.zeros(self.state_dim, dtype=np.float32)
                one_hot[idx] = 1.0
                return torch.FloatTensor(one_hot).unsqueeze(0).to(self.device)

        if isinstance(state, tuple) and len(state) == 2:
            x, y = state
            norm_state = [x / self.grid_height, y / self.grid_width]
            return torch.FloatTensor(norm_state).unsqueeze(0).to(self.device)

        raise ValueError(f"不支持的状态格式: {state}")

    def states_to_tensor(self, states: List) -> torch.Tensor:
        if (
            len(states) > 0
            and isinstance(states[0], (np.ndarray, list))
            and len(states[0]) == self.state_dim
        ):
            return torch.FloatTensor(np.array(states)).to(self.device)

        if self.use_one_hot:
            batch_size = len(states)
            one_hot_batch = np.zeros((batch_size, self.state_dim), dtype=np.float32)
            for i, (x, y) in enumerate(states):
                idx = x * self.grid_width + y
                one_hot_batch[i, idx] = 1.0
            return torch.FloatTensor(one_hot_batch).to(self.device)
        else:
            norm_states = [
                [x / self.grid_height, y / self.grid_width] for x, y in states
            ]
            return torch.FloatTensor(norm_states).to(self.device)

    def choose_action(
        self,
        state: Tuple[int, int],
        valid_actions: List[int] = None,
        training: bool = True,
    ) -> int:
        if valid_actions is None:
            valid_actions = list(range(self.n_actions))

        if training and random.random() < self.epsilon:
            return random.choice(valid_actions)

        with torch.no_grad():
            state_tensor = self.state_to_tensor(state)
            q_values = self.q_network(state_tensor).squeeze()

            valid_q = {a: q_values[a].item() for a in valid_actions}
            return max(valid_q, key=valid_q.get)

    def store_transition(
        self,
        state: Tuple[int, int],
        action: int,
        reward: float,
        next_state: Tuple[int, int],
        done: bool,
    ):
        self.replay_buffer.push(state, action, reward, next_state, done)

    def learn(self) -> Optional[float]:
        if len(self.replay_buffer) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones = self.replay_buffer.sample(
            self.batch_size
        )

        states_t = self.states_to_tensor(states)
        actions_t = torch.LongTensor(actions).to(self.device)
        rewards_t = torch.FloatTensor(rewards).to(self.device)
        next_states_t = self.states_to_tensor(next_states)
        dones_t = torch.FloatTensor(dones).to(self.device)

        current_q = self.q_network(states_t).gather(1, actions_t.unsqueeze(1)).squeeze()

        with torch.no_grad():
            next_actions = self.q_network(next_states_t).max(dim=1)[1].unsqueeze(1)

            next_q = (
                self.target_network(next_states_t).gather(1, next_actions).squeeze()
            )

            target_q = rewards_t + self.gamma * next_q * (1 - dones_t)

        loss = F.smooth_l1_loss(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=1.0)

        self.optimizer.step()

        self.learn_step_counter += 1
        self.training_stats["losses"].append(loss.item())

        return loss.item()

    def update_target_network(self):
        self.target_network.load_state_dict(self.q_network.state_dict())

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def update_stats(self, episode_reward: float, episode_steps: int):
        self.training_stats["episodes"] += 1
        self.training_stats["total_steps"] += episode_steps
        self.training_stats["episode_rewards"].append(episode_reward)
        self.training_stats["episode_steps"].append(episode_steps)

    def get_stats_summary(self, last_n: int = 100) -> Dict:
        rewards = self.training_stats["episode_rewards"]
        steps = self.training_stats["episode_steps"]
        losses = self.training_stats["losses"]

        summary = {
            "total_episodes": self.training_stats["episodes"],
            "total_steps": self.training_stats["total_steps"],
            "current_epsilon": self.epsilon,
            "buffer_size": len(self.replay_buffer),
        }

        if rewards:
            summary["avg_reward_all"] = np.mean(rewards)
            summary["avg_steps_all"] = np.mean(steps)

            if len(rewards) >= last_n:
                summary[f"avg_reward_last_{last_n}"] = np.mean(rewards[-last_n:])
                summary[f"avg_steps_last_{last_n}"] = np.mean(steps[-last_n:])

        if losses:
            summary["avg_loss_last_100"] = np.mean(losses[-100:])

        return summary

    def save(self, filepath: str):
        torch.save(
            {
                "q_network_state_dict": self.q_network.state_dict(),
                "target_network_state_dict": self.target_network.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "epsilon": self.epsilon,
                "training_stats": self.training_stats,
            },
            filepath,
        )
        print(f"DQN 模型已保存到: {filepath}")

    def load(self, filepath: str):
        checkpoint = torch.load(filepath, map_location=self.device)
        self.q_network.load_state_dict(checkpoint["q_network_state_dict"])
        self.target_network.load_state_dict(checkpoint["target_network_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.epsilon = checkpoint["epsilon"]
        self.training_stats = checkpoint["training_stats"]
        print(f"DQN 模型已从 {filepath} 加载")

    def get_q_values(self, state: Tuple[int, int]) -> np.ndarray:
        with torch.no_grad():
            state_tensor = self.state_to_tensor(state)
            q_values = self.q_network(state_tensor).squeeze()
            return q_values.cpu().numpy()

    def print_network_info(self):
        print("\n网络结构:")
        print(self.q_network)

        total_params = sum(p.numel() for p in self.q_network.parameters())
        trainable_params = sum(
            p.numel() for p in self.q_network.parameters() if p.requires_grad
        )
        print(f"\n总参数量: {total_params}")
        print(f"可训练参数量: {trainable_params}")

    def __str__(self) -> str:
        return (
            f"DQNAgent(state_dim={self.state_dim}, n_actions={self.n_actions}, "
            f"epsilon={self.epsilon:.4f}, buffer={len(self.replay_buffer)})"
        )


if __name__ == "__main__":
    from environment import GridEnvironment

    print("=" * 70)
    print("DQN 智能体测试")
    print("=" * 70)

    width = 10
    height = 10
    env = GridEnvironment(width=width, height=height)
    print(f"环境: {env}")

    agent = DQNAgent(
        state_dim=2,
        n_actions=4,
        hidden_dims=[64, 64],
        learning_rate=0.001,
        discount_factor=0.99,
        epsilon=1.0,
        epsilon_decay=0.995,
        buffer_size=10000,
        batch_size=32,
        target_update_freq=10,
        grid_size=(width, height),
    )

    print(f"\n智能体: {agent}")
    agent.print_network_info()

    print("\n" + "=" * 70)
    print("开始训练...")
    print("=" * 70)

    n_episodes = 2000
    max_steps = 1000

    for episode in range(n_episodes):
        state = env.reset()
        episode_reward = 0

        for step in range(max_steps):
            action = agent.choose_action(state, training=True)

            next_state, reward, done, info = env.step(action)

            agent.store_transition(state, action, reward, next_state, done)

            loss = agent.learn()

            episode_reward += reward
            state = next_state

            if done:
                break

        agent.update_stats(episode_reward, step + 1)
        agent.decay_epsilon()

        if (episode + 1) % agent.target_update_freq == 0:
            agent.update_target_network()

        if (episode + 1) % 100 == 0:
            stats = agent.get_stats_summary(last_n=100)
            print(
                f"Episode {episode + 1}: "
                f"平均奖励={stats.get('avg_reward_last_100', 0):.1f}, "
                f"平均步数={stats.get('avg_steps_last_100', 0):.1f}, "
                f"ε={agent.epsilon:.4f}, "
                f"损失={stats.get('avg_loss_last_100', 0):.4f}"
            )

    print("\n训练完成！")

    print("\n" + "=" * 70)
    print("测试学到的策略")
    print("=" * 70)

    state = env.reset()
    print("初始状态:")
    env.render()

    print("\n执行策略:")
    for step in range(20):
        action = agent.choose_action(state, training=False)
        next_state, reward, done, info = env.step(action)

        print(f"{state} --[{env.ACTION_NAMES[action]}]--> {next_state}")

        if done:
            print(f"\n成功到达终点！步数: {step + 1}")
            break

        state = next_state

    print("\n最终状态:")
    env.render()

    print("\n" + "=" * 70)
    print("查看各状态的 Q 值")
    print("=" * 70)

    print(
        f"{'状态':<12} | {'上':>8} | {'下':>8} | {'左':>8} | {'右':>8} | {'最优动作'}"
    )
    print("-" * 70)

    for x in range(env.height):
        for y in range(env.width):
            state = (x, y)
            if state == env.goal:
                continue
            q_values = agent.get_q_values(state)
            best_action = env.ACTION_NAMES[np.argmax(q_values)]
            print(
                f"{str(state):<12} | {q_values[0]:>8.2f} | {q_values[1]:>8.2f} | "
                f"{q_values[2]:>8.2f} | {q_values[3]:>8.2f} | {best_action}"
            )

    print("\n" + "=" * 70)
    print("保存和加载模型")
    print("=" * 70)

    agent.save("checkpoints/dqn_model.pth")

    new_agent = DQNAgent(state_dim=2, n_actions=4)
    new_agent.load("checkpoints/dqn_model.pth")
    print(f"加载后: {new_agent}")
