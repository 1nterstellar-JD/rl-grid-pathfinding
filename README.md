# RL Grid Pathfinding

Implementation of a Reinforcement Learning agent (Dueling DQN) to solve grid pathfinding tasks with random obstacles.

## Features

- **Environment**: 10x10 Grid with random obstacles and goal.
- **Agent**: Dueling DQN architecture (splitting Value and Advantage streams) for better state value estimation.
- **State Representation**: 5x5 Local Grid View + Relative Goal Vector + Last Action (for momentum).
- **Reward Shaping**: Includes a small momentum bonus to encourage straight paths and reduce unnecessary turning.

## Installation

Ensure you have Python 3.8+ and the following dependencies:

```bash
pip install numpy torch
```

## Usage

### Training

To train the agent from scratch:

```bash
python train_obstacles.py --episodes 4000
```

To resume training from a checkpoint:

```bash
python train_obstacles.py --resume --episodes 4000
```

### Verification

To test the trained model on random maps:

```bash
python verify_model.py
```

## Project Structure

- `agent_DQN.py`: Implementation of the Dueling DQN Agent.
- `environment.py`: Grid world environment logic.
- `train_obstacles.py`: Main training loop.
- `verify_model.py`: Script to verify and visualize model performance.