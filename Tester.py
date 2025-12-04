# Run `pip install "gymnasium[atari,accept-rom-license]"` for this example.
import gymnasium as gym

# Create our training environment - Pacman game
env = gym.make("ALE/Pacman-v5", render_mode="human")

# Reset environment to start a new episode
observation, info = env.reset()
# observation: RGB image of shape (250, 160, 3) with values 0-255

print(f"Starting observation shape: {observation.shape}")
print(f"Action space: {env.action_space}")
# Actions: 0=NOOP, 1=UP, 2=RIGHT, 3=LEFT, 4=DOWN

episode_over = False
total_reward = 0
step_count = 0

while not episode_over:
    # Choose an action: 0=NOOP, 1=UP, 2=RIGHT, 3=LEFT, 4=DOWN
    action = env.action_space.sample()  # Random action for now - real agents will be smarter!
    
    # Take the action and see what happens
    observation, reward, terminated, truncated, info = env.step(action)
    
    # reward: points earned for eating food, pellets, ghosts, etc.
    # terminated: True if Pacman dies
    # truncated: True if we hit the time limit
    
    total_reward += reward
    step_count += 1
    episode_over = terminated or truncated
    
    # Optional: print progress every 100 steps
    if step_count % 100 == 0:
        print(f"Step {step_count}, Reward: {total_reward}")

print(f"Episode finished! Total reward: {total_reward}, Steps: {step_count}")
env.close()