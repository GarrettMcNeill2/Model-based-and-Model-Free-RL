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
alpha = 0.5
gamma = 0.9
epsilon = 0.99
decay = True
decay_rate = 0.9999

values = [] # allocate it up here
terminated_tot = 0
truncated_tot = 0
evil_policy_count = 0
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
            max_actions = np.argwhere(Q[current_state] == np.max(Q[current_state])).flatten()
            action = np.random.choice(max_actions)  # exploit

        # get observation
        obs, reward, terminated, truncated, info = env.step(action)
        # check if episode is over
        done = terminated or truncated
        # get next action
        next_action = None
        random_value = np.random.uniform(0, 1)

        if random_value < epsilon:
            next_action = env.action_space.sample()  # explore
        else:
            # if multiple actions are equally good, choose one at random
            max_actions = np.argwhere(Q[obs] == np.max(Q[obs])).flatten()
            next_action =  np.random.choice(max_actions)  # exploit

        temporal_difference = reward + Q[obs, next_action] - Q[current_state, action]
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
                if terminated:
                    terminated_tot += 1
                if truncated:
                    # if top row actions are all up count that to 
                    for i in range(4) : 
                        if np.argmax(Q[i]) == 3:
                            evil_policy_count += 1
                    truncated_tot += 1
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
        plt.pause(0.02)  # pause to see each step (in seconds)


print("Percent Terminated: ", terminated_tot / (terminated_tot + truncated_tot))
print("Percent Truncated: ", truncated_tot / (terminated_tot + truncated_tot))
print("Evil Policy Count: ", evil_policy_count)
print("Evil Policy Percent: ", evil_policy_count / truncated_tot)

# code to hang on last frame
#plot reward over time
plt.clf()  # Clear the current figure
plt.plot(data_points, marker='o', linestyle='None')
plt.xlabel('Episodes (in hundreds)')
plt.ylabel('Total Reward over 500 Test Episodes')
plt.title('SARSA on FrozenLake-v1')
plt.show()

env.close()
