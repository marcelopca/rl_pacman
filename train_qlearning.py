"""
Train Q-Learning Agent on ALE Pac-Man Environment
"""
import gymnasium as gym
import ale_py
from q_learning_agent import QLearningAgent, QLearningTrainer
import numpy as np


def main():
    # Create ALE Pac-Man environment
    print("Creating ALE Pac-Man environment...")
    env = gym.make("ALE/Pacman-v5", render_mode=None)  # No rendering during training for speed
    
    print(f"Action space: {env.action_space}")
    print(f"Observation space: {env.observation_space}")
    
    # Create Q-learning agent
    agent = QLearningAgent(
        action_space=env.action_space,
        learning_rate=0.1,      # Alpha: how much to update Q-values
        discount_factor=0.95,  # Gamma: importance of future rewards
        epsilon=1.0,           # Initial exploration rate (100% random)
        epsilon_decay=0.995,   # Decay rate per episode
        epsilon_min=0.01       # Minimum exploration rate
    )
    
    # Create trainer
    trainer = QLearningTrainer(
        env=env,
        agent=agent,
        num_episodes=1000,           # Number of training episodes
        max_steps_per_episode=10000, # Max steps per episode
        eval_frequency=50,           # Evaluate every N episodes
        eval_episodes=5              # Number of episodes for evaluation
    )
    
    # Train the agent
    trainer.train(verbose=True, show_progress=True)
    
    # Save the trained Q-table
    print("\nSaving Q-table...")
    agent.save_q_table("q_table.pkl")
    print("Q-table saved to q_table.pkl")
    
    # Optional: Final evaluation with rendering (commented out by default)
    # Uncomment the following lines if you want to see the trained agent play
    """
    print("\nRunning final evaluation with rendering...")
    env_render = gym.make("ALE/Pacman-v5", render_mode="human")
    agent_render = QLearningAgent(action_space=env_render.action_space)
    agent_render.load_q_table("q_table.pkl")
    
    observation, info = env_render.reset()
    total_reward = 0
    steps = 0
    
    while steps < 10000:
        action = agent_render.get_action(observation, training=False)
        observation, reward, terminated, truncated, info = env_render.step(action)
        total_reward += reward
        steps += 1
        
        if terminated or truncated:
            break
    
    print(f"\nFinal evaluation episode:")
    print(f"  Total reward: {total_reward:.2f}")
    print(f"  Steps: {steps}")
    
    env_render.close()
    """
    
    env.close()


if __name__ == "__main__":
    main()

