import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

# Create the environment with rgb_array rendering
env = gym.make(
    'FrozenLake-v1',
    desc=None,
    map_name="4x4",
    is_slippery=True, 
    success_rate= 1.0/3.0,  
    reward_schedule=(1, 0, 0),
    render_mode="rgb_array"
)

current_state, info = env.reset()
done = False

data_points = []
episodes = 100000

# Initialize Q-table
Q = np.zeros((env.observation_space.n, env.action_space.n))

# hyperparameters
alpha = 0.9
gamma = 0.9
epsilon = 0.99
decay = True
decay_rate = 0.999

values = [] # allocate it up here

# for all learning episodes
for episode in range(episodes):
    if decay : 
        epsilon = epsilon * decay_rate
    # reset environment
    current_state, info = env.reset()
    done = False

    # while episode not done
    while not done : 
        # select action
        random_value = np.random.uniform(0, 1)
        if random_value < epsilon:
            action = env.action_space.sample()  # explore
        else:
            # if multiple actions are equally good, choose one at random
            # if multiple actions are equally good, choose one at random
            max_actions = np.argwhere(Q[current_state] == np.max(Q[current_state])).flatten()
            action = np.random.choice(max_actions)  # exploit

        # get observation
        obs, reward, terminated, truncated, info = env.step(action)
        # check if episode is over
        done = terminated or truncated
        # update q values
        temporal_difference = reward + gamma * np.max(Q[obs]) - Q[current_state, action]
        Q[current_state, action] = Q[current_state, action] + alpha * temporal_difference
        current_state = obs


    if episode % 100 == 0:
        values = []
        for i in range(500): 
            # play through env using policy 
            current_state, info = env.reset()
            done = False
            total_reward = 0
            while not done :
                action = np.argmax(Q[current_state])  # exploit
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                total_reward += reward
                current_state = obs
            values.append(total_reward)
        data_points.append(sum(values))
    if episode % 1000 == 0:
        print(f"Episode: {episode}, Total Test Reward: {sum(values)}, Epsilon: {epsilon}")


for episode in range(1):
    # play through env using policy 
    current_state, info = env.reset()
    done = False
    while not done:
        action = np.argmax(Q[current_state])  # exploit
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        current_state = obs  
        # Render code
        frame = env.render()  # returns an RGB NumPy array
        plt.imshow(frame)
        plt.axis("off")
        plt.pause(0.2)  # pause to see each step (in seconds)
    

# make graph of reward over time steps 
plt.clf()  # Clear the current figure
plt.plot(data_points)
plt.xlabel('Episodes (in hundreds)')
plt.ylabel('Total Reward over 500 Test Episodes')
plt.title('Q-Learning on FrozenLake-v1')
plt.show()

# code to hang on last frame
#plt.show()

env.close()
