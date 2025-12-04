# RL Pac-Man - Q-Learning Implementation

This project implements Q-Learning for training an agent to play Pac-Man using the ALE (Arcade Learning Environment).

## Files

- `q_learning_agent.py`: Q-Learning agent implementation with epsilon-greedy exploration
- `train_qlearning.py`: Training script for the Q-Learning agent
- `Tester.py`: Simple test script to run the ALE environment
- `pacman_env.py`: Custom environment (not used with ALE)

## Quick Start

### 1. Test the Environment

```bash
python3 Tester.py
```

This will run a random agent in the ALE Pac-Man environment.

### 2. Train Q-Learning Agent

```bash
python3 train_qlearning.py
```

This will:
- Train a Q-Learning agent for 1000 episodes
- Use epsilon-greedy exploration (starts at 100% random, decays to 1%)
- Save the Q-table to `q_table.pkl`
- Evaluate periodically and show training progress

### 3. Load and Test Trained Agent

```python
from q_learning_agent import QLearningAgent
import gymnasium as gym
import ale_py

env = gym.make("ALE/Pacman-v5", render_mode="human")
agent = QLearningAgent(action_space=env.action_space)
agent.load_q_table("q_table.pkl")

observation, info = env.reset()
while True:
    action = agent.get_action(observation, training=False)
    observation, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break
env.close()
```

## Q-Learning Algorithm

The implementation uses:
- **Tabular Q-Learning**: Q-table stores Q(s,a) values for state-action pairs
- **State Discretization**: RGB images are downsampled and hashed to create discrete states
- **Epsilon-Greedy Exploration**: Balances exploration (random) vs exploitation (best action)
- **Q-Learning Update**: `Q(s,a) = Q(s,a) + α[r + γ·max Q(s',a') - Q(s,a)]`

### Hyperparameters

- `learning_rate (α)`: 0.1 - How much to update Q-values
- `discount_factor (γ)`: 0.95 - Importance of future rewards
- `epsilon`: 1.0 → 0.01 - Exploration rate (decays over time)
- `epsilon_decay`: 0.995 - Decay rate per episode

## Notes

- ALE environment provides pixel observations (250x160x3 RGB images)
- States are discretized by downsampling and hashing the image
- The Q-table grows as new states are encountered
- Training can be slow due to large state space - consider function approximation for better performance
