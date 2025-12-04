"""
Q-Learning Agent for Pac-Man
Implements tabular Q-learning with state discretization for ALE environment
"""
import numpy as np
import gymnasium as gym
import ale_py
from collections import defaultdict
import random
from typing import Tuple, Optional
import hashlib
try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False
    # Fallback: create a dummy tqdm that just returns the iterable
    def tqdm(iterable, *args, **kwargs):
        return iterable


class QLearningAgent:
    """
    Q-Learning agent with epsilon-greedy exploration
    """
    
    def __init__(
        self,
        action_space: gym.spaces.Discrete,
        learning_rate: float = 0.1,
        discount_factor: float = 0.95,
        epsilon: float = 1.0,
        epsilon_decay: float = 0.995,
        epsilon_min: float = 0.01
    ):
        self.action_space = action_space
        self.num_actions = action_space.n
        
        # Q-learning parameters
        self.learning_rate = learning_rate  # alpha
        self.discount_factor = discount_factor  # gamma
        self.epsilon = epsilon  # exploration rate
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        
        # Q-table: state -> action -> Q-value
        self.q_table = defaultdict(lambda: np.zeros(self.num_actions))
        
        # Statistics
        self.episode_rewards = []
        self.episode_lengths = []
    
    def _discretize_state(self, observation: np.ndarray) -> str:
        """
        Discretize the observation into a state representation.
        For ALE, observations are RGB images (250, 160, 3).
        We'll downsample and hash the image to create discrete states.
        """
        # Downsample image to reduce state space
        # Take every 10th pixel in each dimension
        downsampled = observation[::10, ::10, :]
        
        # Convert to grayscale and normalize
        gray = np.mean(downsampled, axis=2)
        gray_normalized = (gray / 255.0 * 8).astype(np.uint8)  # Quantize to 8 levels
        
        # Create state hash
        state_hash = hashlib.md5(gray_normalized.tobytes()).hexdigest()[:16]
        return state_hash
    
    def get_action(self, observation: np.ndarray, training: bool = True) -> int:
        """
        Choose an action using epsilon-greedy policy
        """
        state = self._discretize_state(observation)
        
        if training and random.random() < self.epsilon:
            # Explore: random action
            return self.action_space.sample()
        else:
            # Exploit: choose best action according to Q-table
            q_values = self.q_table[state]
            # Break ties randomly
            max_q = np.max(q_values)
            best_actions = np.where(q_values == max_q)[0]
            return random.choice(best_actions)
    
    def update(
        self,
        observation: np.ndarray,
        action: int,
        reward: float,
        next_observation: np.ndarray,
        terminated: bool,
        truncated: bool
    ):
        """
        Update Q-table using Q-learning update rule:
        Q(s,a) = Q(s,a) + alpha * [r + gamma * max Q(s',a') - Q(s,a)]
        """
        state = self._discretize_state(observation)
        next_state = self._discretize_state(next_observation)
        
        # Current Q-value
        current_q = self.q_table[state][action]
        
        # Maximum Q-value for next state
        if terminated or truncated:
            # Terminal state: no future rewards
            max_next_q = 0.0
        else:
            max_next_q = np.max(self.q_table[next_state])
        
        # Q-learning update
        td_target = reward + self.discount_factor * max_next_q
        td_error = td_target - current_q
        self.q_table[state][action] += self.learning_rate * td_error
    
    def decay_epsilon(self):
        """Decay exploration rate"""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
    
    def save_q_table(self, filepath: str):
        """Save Q-table to file"""
        import pickle
        with open(filepath, 'wb') as f:
            pickle.dump(dict(self.q_table), f)
    
    def load_q_table(self, filepath: str):
        """Load Q-table from file"""
        import pickle
        with open(filepath, 'rb') as f:
            self.q_table = defaultdict(lambda: np.zeros(self.num_actions), pickle.load(f))


class QLearningTrainer:
    """
    Trainer for Q-learning agent
    """
    
    def __init__(
        self,
        env: gym.Env,
        agent: QLearningAgent,
        num_episodes: int = 1000,
        max_steps_per_episode: int = 10000,
        eval_frequency: int = 50,
        eval_episodes: int = 5
    ):
        self.env = env
        self.agent = agent
        self.num_episodes = num_episodes
        self.max_steps_per_episode = max_steps_per_episode
        self.eval_frequency = eval_frequency
        self.eval_episodes = eval_episodes
        
        # Training statistics
        self.training_rewards = []
        self.eval_rewards = []
    
    def train_episode(self, episode: int, render: bool = False) -> Tuple[float, int]:
        """
        Train for one episode
        Returns: (total_reward, episode_length)
        """
        observation, info = self.env.reset()
        total_reward = 0
        steps = 0
        
        for step in range(self.max_steps_per_episode):
            # Choose action
            action = self.agent.get_action(observation, training=True)
            
            # Take step
            next_observation, reward, terminated, truncated, info = self.env.step(action)
            
            # Update Q-table
            self.agent.update(observation, action, reward, next_observation, terminated, truncated)
            
            total_reward += reward
            steps += 1
            
            if render:
                self.env.render()
            
            if terminated or truncated:
                break
            
            observation = next_observation
        
        # Decay epsilon after episode
        self.agent.decay_epsilon()
        
        return total_reward, steps
    
    def evaluate(self, render: bool = False) -> float:
        """
        Evaluate agent performance (no exploration)
        Returns: average reward over eval_episodes
        """
        total_reward = 0
        
        for _ in range(self.eval_episodes):
            observation, info = self.env.reset()
            episode_reward = 0
            steps = 0
            
            for step in range(self.max_steps_per_episode):
                # No exploration during evaluation
                action = self.agent.get_action(observation, training=False)
                observation, reward, terminated, truncated, info = self.env.step(action)
                
                episode_reward += reward
                steps += 1
                
                if render:
                    self.env.render()
                
                if terminated or truncated:
                    break
            
            total_reward += episode_reward
        
        return total_reward / self.eval_episodes
    
    def train(self, verbose: bool = True, show_progress: bool = True):
        """
        Main training loop
        """
        print("Starting Q-Learning Training...")
        print(f"Episodes: {self.num_episodes}")
        print(f"Learning rate: {self.agent.learning_rate}")
        print(f"Discount factor: {self.agent.discount_factor}")
        print(f"Initial epsilon: {self.agent.epsilon}")
        print("-" * 50)
        
        # Create progress bar
        if show_progress and TQDM_AVAILABLE:
            pbar = tqdm(
                range(self.num_episodes),
                desc="Training",
                unit="episode",
                ncols=100,
                bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]'
            )
        else:
            pbar = range(self.num_episodes)
        
        for episode in pbar:
            # Train one episode
            reward, steps = self.train_episode(episode, render=False)
            self.training_rewards.append(reward)
            
            # Update progress bar
            if show_progress and TQDM_AVAILABLE:
                avg_reward = np.mean(self.training_rewards[-10:]) if len(self.training_rewards) >= 10 else np.mean(self.training_rewards)
                pbar.set_postfix({
                    'Reward': f'{reward:.1f}',
                    'Avg': f'{avg_reward:.1f}',
                    'Epsilon': f'{self.agent.epsilon:.3f}',
                    'Q-size': len(self.agent.q_table)
                })
            
            # Periodic evaluation
            if (episode + 1) % self.eval_frequency == 0:
                eval_reward = self.evaluate(render=False)
                self.eval_rewards.append(eval_reward)
                if verbose and not show_progress:
                    print(f"Episode {episode + 1}/{self.num_episodes} | "
                          f"Reward: {reward:.2f} | "
                          f"Avg Reward (last 10): {np.mean(self.training_rewards[-10:]):.2f} | "
                          f"Eval Reward: {eval_reward:.2f} | "
                          f"Epsilon: {self.agent.epsilon:.3f} | "
                          f"Q-table size: {len(self.agent.q_table)}")
                elif show_progress and TQDM_AVAILABLE:
                    pbar.write(f"  Evaluation (episode {episode + 1}): Average reward: {eval_reward:.2f}")
        
        if show_progress and TQDM_AVAILABLE:
            pbar.close()
        
        print("\nTraining completed!")
        print(f"Final epsilon: {self.agent.epsilon:.3f}")
        print(f"Final Q-table size: {len(self.agent.q_table)}")
        print(f"Average training reward (last 100): {np.mean(self.training_rewards[-100:]):.2f}")
        if self.eval_rewards:
            print(f"Average evaluation reward: {np.mean(self.eval_rewards):.2f}")

