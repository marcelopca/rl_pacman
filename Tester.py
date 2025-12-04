# ALE Pac-Man Environment for CS238
import gymnasium as gym
import ale_py

# Create ALE Pac-Man environment (traditional simulation)
env = gym.make("ALE/Pacman-v5", render_mode="human")

# Reset environment to start a new episode
observation, info = env.reset()

print(f"Starting observation shape: {observation.shape}")
print(f"Action space: {env.action_space}")
# ALE Actions: 0=NOOP, 1=FIRE, 2=UP, 3=RIGHT, 4=LEFT, 5=DOWN, etc.

episode_over = False
total_reward = 0
step_count = 0

while not episode_over:
    # Choose an action (random for testing)
    action = env.action_space.sample()
    
    # Take the action and see what happens
    observation, reward, terminated, truncated, info = env.step(action)
    
    total_reward += reward
    step_count += 1
    episode_over = terminated or truncated
    
    # Print progress every 100 steps
    if step_count % 100 == 0:
        print(f"Step {step_count}, Total Reward: {total_reward}")

print(f"Episode finished! Total reward: {total_reward}, Steps: {step_count}")
env.close()