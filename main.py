import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

# Hyperparameters
episodes = 600
epsilon = 0.20
epsilon_decay_rate = 0.005
min_epsilon = 0
discount_factor = 0.95
learning_rate = 0.7
goal_state = 15

trap_penalty = -0.01

# Create environment and q table
env = gym.make("FrozenLake-v1", desc=None, map_name="4x4", is_slippery=True, render_mode='human')
q = np.zeros((env.observation_space.n, env.action_space.n))

# Create rng for exploration
rng = np.random.default_rng()

# Create array to track episode returns
episode_returns = np.zeros(episodes)

# After obtaining a reward, transform all negative values in the table to 0
def back_to_zero():
    for state in range(q.shape[0]):
        for action in range(q.shape[1]):
            q[state, action] = 0 if q[state, action] < 0 else q[state, action]


# Run the episodes
for i in range(episodes):
    # Reset the state per episode
    state = env.reset()[0]

    truncated = False  # Not more than 200 experiences
    terminated = False  # Terminal state reached

    episode_return = 0  # Tracks current episode's reward

    # Generate new episode on a experience-by-experience basis
    while not truncated and not terminated:
        if np.max(q[state, :]) == 0 or rng.random() < epsilon:  # Explore and take action that isn't reversed of the previous
            action = env.action_space.sample()
        else:  # Exploit
            action = np.argmax(q[state, :])

        # Step, then update q-value of current state
        new_state, reward, terminated, truncated, prob = env.step(action)

        # Penalize for stepping into trap
        if new_state != goal_state and terminated:
            reward = trap_penalty
        
        # Update q-value
        q[state, action] = q[state, action] + learning_rate * (
            reward + discount_factor * np.max(q[new_state, :]) - q[state, action]
        )

        # Decay epsilon if reward received
        if reward == 1:
            episode_return = 1
            epsilon = max(epsilon - epsilon_decay_rate, 0)
        else:
            episode_return += reward

        
        state = new_state  # Update state

    # After every episode
    # -------------------

    print(f"Episode {i+1}")
    episode_returns[i] = episode_return # Update reward for current episode

    back_to_zero()  # Zeroify negative entries in q-table

    # When epsilon has reached, do minimal exploration. Learning more could result in overfitting.
    if epsilon == min_epsilon:
        print('Min epsilon reached!')
        learning_rate = 0.0001



# After training is complete
# --------------------------

avg_episode_returns = np.zeros(episodes) # Calculate average cumulative episode returns

for t in range(episodes):
    # Calculate average episode return for past 100 episodes
    avg_episode_returns[t] = np.average(episode_returns[max(0, t-100): t+1])

plt.plot(avg_episode_returns)
plt.savefig('frozen_lake4x4.png')


        
