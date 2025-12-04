# Q-Learning Algorithm Explanation

## Overview

Q-Learning is a **model-free, off-policy** reinforcement learning algorithm that learns the optimal action-value function Q(s,a) - the expected cumulative reward for taking action `a` in state `s` and following the optimal policy thereafter.

## Core Concept

**Q-value**: Q(s,a) represents "how good" it is to take action `a` in state `s`.

The goal is to learn Q*(s,a) - the optimal Q-function that tells us the best possible action in each state.

## The Q-Learning Update Equation

```
Q(s,a) ← Q(s,a) + α[r + γ·max Q(s',a') - Q(s,a)]
```

Where:
- **α (alpha)**: Learning rate (0.1) - how much to update
- **r**: Immediate reward received
- **γ (gamma)**: Discount factor (0.95) - importance of future rewards
- **s'**: Next state after taking action `a`
- **max Q(s',a')**: Best Q-value in the next state

**Breaking it down:**
1. **TD Target**: `r + γ·max Q(s',a')` - what we think the Q-value should be
2. **TD Error**: `[TD Target - Q(s,a)]` - how wrong we were
3. **Update**: Move Q(s,a) toward the target by `α × TD Error`

## Implementation Components

### 1. State Discretization (`_discretize_state`)

**Problem**: ALE gives us RGB images (250×160×3 = 120,000 values) - too many states!

**Solution**: Convert continuous observations to discrete states:
```python
# 1. Downsample: Take every 10th pixel → 25×16 image
downsampled = observation[::10, ::10, :]

# 2. Convert to grayscale
gray = np.mean(downsampled, axis=2)

# 3. Quantize: Reduce to 8 brightness levels
gray_normalized = (gray / 255.0 * 8).astype(np.uint8)

# 4. Hash: Create unique state ID
state_hash = hashlib.md5(gray_normalized.tobytes()).hexdigest()[:16]
```

**Result**: Similar game screens map to the same state, making learning feasible.

### 2. Q-Table

**Structure**: Dictionary mapping `state → [Q-value for each action]`

```python
q_table = {
    "state_abc123": [0.5, -0.2, 1.3, 0.8, 0.1],  # Q-values for 5 actions
    "state_def456": [2.1, 1.5, 0.3, -0.5, 0.9],
    ...
}
```

**Initialization**: All Q-values start at 0 (or can be random)

### 3. Epsilon-Greedy Action Selection (`get_action`)

**Problem**: Need to balance exploration (try new things) vs exploitation (use what we know)

**Solution**: Epsilon-greedy policy:
- **With probability ε**: Explore (random action)
- **With probability 1-ε**: Exploit (best action from Q-table)

```python
if random.random() < epsilon:
    action = random_action()  # Explore
else:
    action = argmax(Q[state])   # Exploit
```

**Epsilon Decay**: Start at 1.0 (100% random), decay to 0.01 (1% random)
- Early training: Mostly explore to learn the environment
- Late training: Mostly exploit to use learned knowledge

### 4. Q-Value Update (`update`)

**The Learning Step**:

```python
# Current Q-value for state-action pair
current_q = Q[state][action]

# Best Q-value in next state (if not terminal)
if terminated:
    max_next_q = 0  # No future rewards
else:
    max_next_q = max(Q[next_state])  # Best action in next state

# Compute TD target and error
td_target = reward + gamma * max_next_q
td_error = td_target - current_q

# Update Q-value
Q[state][action] += learning_rate * td_error
```

**What this does**: 
- If reward is high → increase Q(s,a)
- If next state has high Q-values → increase Q(s,a)
- Moves Q(s,a) toward the "true" value gradually

## Training Loop

### Single Episode (`train_episode`)

```
1. Reset environment → get initial observation
2. For each step:
   a. Choose action (epsilon-greedy)
   b. Take action → get (reward, next_observation, done)
   c. Update Q-table: Q(s,a) using Q-learning update
   d. Move to next state
   e. If done, break
3. Decay epsilon (explore less over time)
4. Return total reward and steps
```

### Full Training (`train`)

```
For each episode (1 to N):
    1. Run train_episode() → learn from experience
    2. Record statistics (reward, Q-table size)
    3. Every K episodes: Evaluate (no exploration)
    4. Print progress
```

## Key Properties

### 1. **Off-Policy Learning**
- Learns optimal policy while following exploration policy
- Doesn't need to follow the policy it's learning

### 2. **Model-Free**
- Doesn't need to know transition probabilities P(s'|s,a)
- Learns directly from experience (s, a, r, s')

### 3. **Tabular Method**
- Stores Q-values in a table
- Works well for discrete, finite state spaces
- Can be slow for very large state spaces

## Example Walkthrough

**Episode 1, Step 1:**
- State: "abc123" (discretized game screen)
- Action: 2 (RIGHT) - chosen randomly (ε=1.0)
- Reward: +10 (ate a pellet)
- Next state: "def456"

**Update:**
```
Q("abc123", 2) = 0 (initial)
max Q("def456") = 0 (initial)
TD Target = 10 + 0.95 × 0 = 10
TD Error = 10 - 0 = 10
Q("abc123", 2) = 0 + 0.1 × 10 = 1.0
```

**Episode 1, Step 2:**
- State: "def456"
- Action: 2 (RIGHT) - random
- Reward: -500 (caught by ghost!)
- Next state: terminal

**Update:**
```
Q("def456", 2) = 0
TD Target = -500 + 0.95 × 0 = -500
Q("def456", 2) = 0 + 0.1 × (-500) = -50
```

**Later, Episode 50:**
- State: "abc123"
- Action: 2 (RIGHT) - chosen because Q("abc123", 2) = 1.0 is highest
- Reward: +10
- Next state: "def456"

**Update:**
```
Q("abc123", 2) = 1.0
max Q("def456") = -50 (we learned this is bad!)
TD Target = 10 + 0.95 × (-50) = -37.5
TD Error = -37.5 - 1.0 = -38.5
Q("abc123", 2) = 1.0 + 0.1 × (-38.5) = -2.85
```

The agent learns that going RIGHT from "abc123" leads to a bad state, so it updates the Q-value downward.

## Convergence

As training progresses:
1. **Q-values converge** to optimal Q*(s,a)
2. **Epsilon decays** → agent exploits more
3. **Performance improves** → agent makes better decisions
4. **Q-table grows** → agent sees more states

## Limitations

1. **State Space Explosion**: With pixel observations, state space is huge
2. **Memory**: Q-table can grow very large
3. **Generalization**: Similar states treated as different (hashing issue)
4. **Slow Learning**: Many episodes needed for complex environments

## Improvements (Future)

- **Function Approximation**: Use neural networks (Deep Q-Network)
- **Better State Representation**: Extract features instead of raw pixels
- **Experience Replay**: Store and reuse past experiences
- **Double Q-Learning**: Reduce overestimation bias

