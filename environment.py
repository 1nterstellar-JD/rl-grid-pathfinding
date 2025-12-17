import numpy as np
import random
from typing import Tuple, List, Optional


class GridEnvironment:
    ACTION_UP = 0
    ACTION_DOWN = 1
    ACTION_LEFT = 2
    ACTION_RIGHT = 3

    ACTION_NAMES = ["上", "下", "左", "右"]

    ACTION_EFFECTS = {
        0: (-1, 0),
        1: (1, 0),
        2: (0, -1),
        3: (0, 1),
    }

    CELL_EMPTY = 0
    CELL_OBSTACLE = 1
    CELL_START = 2
    CELL_GOAL = 3

    def __init__(
        self,
        width: int = 5,
        height: int = 5,
        start: Tuple[int, int] = (0, 0),
        goal: Tuple[int, int] = None,
        obstacles: List[Tuple[int, int]] = None,
    ):
        self.width = width
        self.height = height
        self.start = start
        self.goal = goal if goal is not None else (height - 1, width - 1)
        self.obstacles = set(obstacles) if obstacles else set()

        self._validate_params()

        self.n_actions = 4
        self.n_states = width * height

        self.agent_pos = None
        self.last_action = None

        self.grid = self._create_grid()

        self.reset()

    def _validate_params(self):
        if not self._is_valid_pos(self.start):
            raise ValueError(f"起点 {self.start} 超出网格范围")
        if not self._is_valid_pos(self.goal):
            raise ValueError(f"终点 {self.goal} 超出网格范围")

        if self.start in self.obstacles:
            raise ValueError("起点不能是障碍物")
        if self.goal in self.obstacles:
            raise ValueError("终点不能是障碍物")

        if self.start == self.goal:
            raise ValueError("起点和终点不能相同")

    def _is_valid_pos(self, pos: Tuple[int, int]) -> bool:
        x, y = pos
        return 0 <= x < self.height and 0 <= y < self.width

    def _create_grid(self) -> np.ndarray:
        grid = np.zeros((self.height, self.width), dtype=np.int32)

        for obs in self.obstacles:
            grid[obs[0], obs[1]] = self.CELL_OBSTACLE

        grid[self.start[0], self.start[1]] = self.CELL_START
        grid[self.goal[0], self.goal[1]] = self.CELL_GOAL

        return grid

    def reset(self) -> Tuple[int, int]:
        self.agent_pos = self.start
        self.steps = 0
        self.last_action = None
        return self.agent_pos

    def step(self, action: int) -> Tuple[Tuple[int, int], float, bool, dict]:
        if action not in self.ACTION_EFFECTS:
            raise ValueError(f"无效动作: {action}")

        self.steps += 1

        dx, dy = self.ACTION_EFFECTS[action]
        new_x = self.agent_pos[0] + dx
        new_y = self.agent_pos[1] + dy
        new_pos = (new_x, new_y)

        info = {"action": self.ACTION_NAMES[action]}

        if not self._is_valid_pos(new_pos):
            reward = -0.5
            info["event"] = "hit_wall"
            return self.agent_pos, reward, False, info

        if new_pos in self.obstacles:
            reward = -1.0
            info["event"] = "hit_obstacle"
            return self.agent_pos, reward, False, info

        gamma = 0.99
        phi_prev = -self.get_manhattan_distance(self.agent_pos)
        self.agent_pos = new_pos

        if self.agent_pos == self.goal:
            reward = 10.0
            info["event"] = "reach_goal"
            info["total_steps"] = self.steps
            return self.agent_pos, reward, True, info

        phi_curr = -self.get_manhattan_distance(self.agent_pos)

        shaping = (gamma * phi_curr - phi_prev) * 0.05

        reward = -0.01 + shaping

        # Reward for momentum (keeping the same direction)
        if self.last_action is not None and action == self.last_action:
            reward += 0.002

        self.last_action = action
        info["event"] = "move"

        return self.agent_pos, reward, False, info

    def get_valid_actions(self, pos: Tuple[int, int] = None) -> List[int]:
        if pos is None:
            pos = self.agent_pos

        valid_actions = []
        for action, (dx, dy) in self.ACTION_EFFECTS.items():
            new_x = pos[0] + dx
            new_y = pos[1] + dy
            new_pos = (new_x, new_y)

            if self._is_valid_pos(new_pos) and new_pos not in self.obstacles:
                valid_actions.append(action)

        return valid_actions

    def state_to_index(self, state: Tuple[int, int]) -> int:
        return state[0] * self.width + state[1]

    def index_to_state(self, index: int) -> Tuple[int, int]:
        return (index // self.width, index % self.width)

    def render(
        self, mode: str = "text", path: List[Tuple[int, int]] = None
    ) -> Optional[str]:
        if mode == "array":
            render_grid = self.grid.copy()
            return render_grid

        symbols = {
            self.CELL_EMPTY: "·",
            self.CELL_OBSTACLE: "█",
            self.CELL_START: "S",
            self.CELL_GOAL: "G",
        }

        path_set = set(path) if path else set()

        lines = []
        lines.append("┌" + "─" * (self.width * 2 + 1) + "┐")

        for i in range(self.height):
            row = "│ "
            for j in range(self.width):
                pos = (i, j)
                if pos == self.agent_pos:
                    row += "A "
                elif pos == self.goal:
                    row += "G "
                elif pos == self.start:
                    row += "S "
                elif pos in self.obstacles:
                    row += "█ "
                elif pos in path_set:
                    row += "* "
                else:
                    row += "· "
            row += "│"
            lines.append(row)

        lines.append("└" + "─" * (self.width * 2 + 1) + "┘")

        result = "\n".join(lines)
        print(result)
        return result

    def get_manhattan_distance(self, pos: Tuple[int, int] = None) -> int:
        if pos is None:
            pos = self.agent_pos
        return abs(pos[0] - self.goal[0]) + abs(pos[1] - self.goal[1])

    def get_optimal_steps(self) -> int:
        return self.get_manhattan_distance(self.start)

    def __str__(self) -> str:
        return f"GridEnvironment({self.height}x{self.width}, start={self.start}, goal={self.goal})"

    def __repr__(self) -> str:
        return self.__str__()

    def reset_obstacles(self, obstacles: List[Tuple[int, int]]):
        self.obstacles = set(obstacles)
        self.grid = self._create_grid()

    def is_solvable(self) -> bool:
        queue = [self.start]
        visited = {self.start}

        while queue:
            curr = queue.pop(0)
            if curr == self.goal:
                return True

            for dx, dy in self.ACTION_EFFECTS.values():
                nx, ny = curr[0] + dx, curr[1] + dy
                if self._is_valid_pos((nx, ny)) and (nx, ny) not in self.obstacles:
                    if (nx, ny) not in visited:
                        visited.add((nx, ny))
                        queue.append((nx, ny))
        return False

    def generate_random_obstacles(self, density: float = 0.2):
        max_attempts = 100
        n_obstacles = int(self.width * self.height * density)

        for _ in range(max_attempts):
            obstacles = set()
            while len(obstacles) < n_obstacles:
                x = random.randint(0, self.height - 1)
                y = random.randint(0, self.width - 1)
                pos = (x, y)

                if pos == self.start or pos == self.goal:
                    continue

                obstacles.add(pos)

            self.reset_obstacles(list(obstacles))
            if self.is_solvable():
                return

        print("警告: 无法生成可解地图，减少障碍物密度重试...")
        self.generate_random_obstacles(density * 0.8)

    def get_local_observation(self, pos: Tuple[int, int] = None) -> np.ndarray:
        if pos is None:
            pos = self.agent_pos

        obs = np.zeros(4, dtype=np.float32)

        for action, (dx, dy) in self.ACTION_EFFECTS.items():
            new_x = pos[0] + dx
            new_y = pos[1] + dy
            new_pos = (new_x, new_y)

            if not self._is_valid_pos(new_pos) or new_pos in self.obstacles:
                obs[action] = 1.0
            else:
                obs[action] = 0.0

        return obs

    def get_local_grid(
        self, pos: Tuple[int, int] = None, view_size: int = 5
    ) -> np.ndarray:
        if pos is None:
            pos = self.agent_pos

        if view_size % 2 == 0:
            raise ValueError("view_size must be odd")

        half = view_size // 2
        local_grid = np.ones((view_size, view_size), dtype=np.float32)

        for i in range(view_size):
            for j in range(view_size):
                abs_x = pos[0] - half + i
                abs_y = pos[1] - half + j

                check_pos = (abs_x, abs_y)

                if self._is_valid_pos(check_pos) and check_pos not in self.obstacles:
                    local_grid[i, j] = 0.0

        return local_grid.flatten()


if __name__ == "__main__":
    print("=" * 50)
    print("测试1: 创建基本环境")
    print("=" * 50)

    env = GridEnvironment(width=5, height=5)
    print(f"环境: {env}")
    print(f"状态空间大小: {env.n_states}")
    print(f"动作空间大小: {env.n_actions}")
    print(f"最优步数: {env.get_optimal_steps()}")
    print("\n初始状态:")
    env.render()

    print("\n" + "=" * 50)
    print("测试2: 执行动作序列")
    print("=" * 50)

    state = env.reset()
    print(f"初始位置: {state}")

    actions = [1, 1, 3, 3, 1, 3]
    for action in actions:
        next_state, reward, done, info = env.step(action)
        print(
            f"动作: {info['action']}, 新位置: {next_state}, 奖励: {reward}, 事件: {info['event']}"
        )
        if done:
            print(f"到达终点！总步数: {info['total_steps']}")
            break

    print("\n最终状态:")
    env.render()

    print("\n" + "=" * 50)
    print("测试3: 带障碍物的环境")
    print("=" * 50)

    obstacles = [(1, 1), (1, 2), (2, 1)]
    env_obs = GridEnvironment(width=5, height=5, obstacles=obstacles)
    print("带障碍物的环境:")
    env_obs.render()
    print(
        f"当前位置的有效动作: {[env_obs.ACTION_NAMES[a] for a in env_obs.get_valid_actions()]}"
    )

    print("\n" + "=" * 50)
    print("测试4: 边界碰撞")
    print("=" * 50)

    env.reset()
    state, reward, done, info = env.step(env.ACTION_UP)
    print(f"从起点向上: 位置={state}, 奖励={reward}, 事件={info['event']}")

    state, reward, done, info = env.step(env.ACTION_LEFT)
    print(f"从起点向左: 位置={state}, 奖励={reward}, 事件={info['event']}")
