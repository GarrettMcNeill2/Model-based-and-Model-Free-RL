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

# Initialize known transition table ( with magic state being 16 )
transition_table = np.zeros((env.action_space.n, env.observation_space.n + 1, env.observation_space.n + 1))

# at start, all transitions lead to state 16
for action in range(env.action_space.n) : 
    # for each state
    for state in range(env.observation_space.n + 1) : 
        transition_table[action, state, 16] = 1.0

# dict where keys map to a state, and values are a 2d array where row is action, col is resulting states
state_action_history = dict()
for i in range(env.observation_space.n + 1) : 
    state_action_history[i] = [[0 for _ in range(env.observation_space.n + 1)] for _ in range(env.action_space.n)]


# dict where keys map to a state, and values are a array of (total reward observed, number of times observed)
reward_history = dict()
for i in range(env.observation_space.n + 1) : 
    reward_history[i] = [[0, 0] for _ in range(env.observation_space.n + 1)]


# reward table - assume best for now 
# this is the "known" reward table
# hyper parameters 
gamma = 0.9
known_threshold = 100
reward_threshold = 40

# start with maximum optimism values for utilitys and rewards
utility = [1 for _ in range(env.observation_space.n + 1)]
state_rewards = [1 for _ in range(env.observation_space.n + 1)] # R-max for env
bad_terminal_states = []

def policy_iteration(initial_policy, reward,  mod_val_limit = 10, discount_factor=gamma) : 
    diff = 1
    # while our policy is still changing

    while diff != 0 : 
        diff = 0 # reset 
        new_policy = initial_policy.copy()

        # run modified value iteration to get utility for policy
        for iter in range(mod_val_limit) : 
            # action to take according to policy
            old_utilities = utility.copy()

            # calculate expected utility
            for state in range(env.observation_space.n) :
                if state in bad_terminal_states:
                    continue  # Skip updating terminal states
                action = initial_policy[state]
                utility[state] = state_rewards[state] + discount_factor * sum(
                    transition_table[action, state, next_state] * old_utilities[next_state]
                    for next_state in range(env.observation_space.n + 1)
                )
            
            # Keep magic state optimistic - always higher than any real state
            max_real_utility = max(utility[:env.observation_space.n])
            utility[16] = max(1.0, max_real_utility + 0.1)  # Always stay optimistic



        # improve policy 
        for state in range(env.observation_space.n) :

            if state in bad_terminal_states :
                continue


            # get best action in this state according to utility 
            best_action = None
            best_value = float('-inf')
            for action in range(env.action_space.n) :
                expected_utility = 0.0

                for next_state in range(env.observation_space.n + 1) : 
                    transition_prob = transition_table[action, state, next_state]
                    expected_utility += transition_prob * (state_rewards[state] + discount_factor * utility[next_state])

                if expected_utility > best_value : 
                    best_value = expected_utility
                    best_action = action
                #print(f"State {state}, Action {action}, Expected Utility: {expected_utility}")
            #print(f"Best action for state {state} is {best_action} with value {best_value}")
            new_policy[state] = best_action

        for state in range(env.observation_space.n):
            if state not in bad_terminal_states and new_policy[state] != initial_policy[state]:
                diff += 1
        initial_policy = new_policy
    print("Magic state utility: ", utility[16])
    return initial_policy


# index corresponds to state, value corresponds to action
policy = [0 for _ in range(env.observation_space.n + 1)]

# build initial policy 
known_flags = [[False, False, False, False] for _ in range(env.observation_space.n)]
reward_flags = [False for _ in range(env.observation_space.n)]
def test(iterations=10) : 
    values = []
    for i in range(iterations): 
        # play through env using policy 
        current_state, info = env.reset()
        done = False
        total_reward = 0
        while not done :
            action = policy[current_state]  # exploit
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            total_reward += reward
            current_state = obs
        values.append(total_reward)
    return sum(values)


curr_num = 0
# explore / train
while not all([all(known_flags[state]) for state in range(env.observation_space.n)]) :
    
    # reset environment
    current_state, info = env.reset()
    done = False
    # play through episode '
    while not done : 
        # act according to policy 
        action = policy[current_state]
        obs, reward, terminated, truncated, info = env.step(action)
        # update observations
        done = terminated or truncated

        # monitor for terminal states, and update rewards accordingly
        # since these are terminal they'll never be updated and if negative
        # would have incorrect optimistic values
        # if done and cause was terminal state not truncation
        if done and terminated:
            if reward == 1.0:  # Goal state
                state_rewards[obs] = 1.0
            else:  # Hole states
                bad_terminal_states.append(obs)
                utility[obs] = 0.0
                state_rewards[obs] = 0.0

            # set known flag for this state
            for i in range(4):
                known_flags[obs][i] = True


        state_action_history[current_state][action][obs] += 1
        reward_history[current_state][obs][0] += reward
        reward_history[current_state][obs][1] += 1

        current_state = obs


    # episode over

    # check each state if we should update reward estimates
    for state in range(env.observation_space.n) : 
        total_counts = sum([reward_history[state][next_state][1] for next_state in range(env.observation_space.n + 1)])
        if total_counts >= reward_threshold and reward_flags[state] == False: 
            # update reward estimate for this state
            total_reward = sum([reward_history[state][next_state][0] for next_state in range(env.observation_space.n + 1)])
            estimated_reward = total_reward / total_counts
            state_rewards[state] = estimated_reward
            reward_flags[state] = True
            print("*")
            print(f"Updated reward estimate for state {state} to {estimated_reward} after {curr_num} episodes.")
            print("*")

    # check if any state-action pairs are now known
    for state in range(env.observation_space.n) : 
        for action in range(env.action_space.n) : 
            total_transitions = sum(state_action_history[state][action])
            if total_transitions >= known_threshold and not known_flags[state][action] : 
                known_flags[state][action] = True
                # update transition table
                for next_state in range(env.observation_space.n + 1) : 
                    transition_table[action, state, next_state] = state_action_history[state][action][next_state] / total_transitions
                print("--------------------------")
                print(f"State {state}, Action {action} is now known after {curr_num} episodes.")
                # run policy iteration to update policy 
                # print known flags 
                policy = policy_iteration(policy, state_rewards, 20)


                print(f"Transition table for action {action} in state {state}: ")
                for i in range(4) : 
                    for j in range(4) : 
                        idx = i * 4 + j
                        print(f"{transition_table[action][state][idx]} ", end="")
                    print()
                print("State rewards: ")
                for i in range(4) : 
                    for j in range(4) : 
                        idx = i * 4 + j
                        print(f"{state_rewards[idx]:.2f} ", end="")
                    print()
                print("Utility: ")
                for i in range(4) : 
                    for j in range(4) : 
                        idx = i * 4 + j
                        print(f"{utility[idx]:.2f} ", end="")
                    print()
                print("New policy: ")
                for i in range(4) : 
                    for j in range(4) : 
                        idx = i * 4 + j
                        print(f"{policy[idx]} ", end="")
                    print()
                print("--------------------------")
                # test for some iterations
                data_points.append(test(500))
            

    curr_num += 1
    if curr_num % 10000 == 0 :
        print(f"Episode {curr_num } complete.")
        print("Known flags: ")
        for state in range(env.observation_space.n) : 
            for action in range(env.action_space.n) : 
                print(f"State {state}, Action {action} status: {known_flags[state][action]}")

        print(all([all(known_flags[state]) for state in range(env.observation_space.n)]))

# all transitions are known
print("Finished after ", curr_num, " episodes.")
# play through once to see
for episode in range(1):
    # play through env using policy 
    current_state, info = env.reset()
    done = False
    while not done:
        action = np.argmax(policy[current_state])  # exploit
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        current_state = obs  
        # Render code
        frame = env.render()  # returns an RGB NumPy array
        plt.imshow(frame)
        plt.axis("off")
        plt.pause(0.2)  # pause to see each step (in seconds)
    

# show the resulting graph 
plt.clf()  # Clear the current figure
plt.plot(data_points)
plt.xlabel('Changes in Policy')
plt.ylabel('Total Reward over 500 Test Episodes')
plt.title('R-Max on FrozenLake-v1')
plt.show()




env.close()
