import gymnasium as gym
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

env = gym.make("MountainCarContinuous-v0", render_mode="human")

# for this problem observation=state

u_dim = env.action_space.shape[0]
x_dim = env.observation_space.shape[0]
data_input = np.zeros((0,x_dim+u_dim))
data_target = np.zeros((0,x_dim))
n_data = 1000

x_state, info = env.reset()

for t in range(n_data):
    #u_controls = env.action_space.sample() # agent policy that uses the observation and info
    u_controls = np.sin([0.01*t*t])  + np.random.uniform(-0.5, 0.5)
    x_prev = x_state
    x_state, reward, terminated, truncated, info = env.step(u_controls)
    # terminated = a terminal state (often goal state, sometimes kill state, typically with pos/neg reward) is reached;
    # formally: the infinite MPD transitions to a deadlock nirvana state with eternal zero rewards
    # truncated = the simulation is ’artificially’ truncated by some time limited - that’s actually formally inconsistent to t

    data_input = np.vstack([data_input, np.concatenate([x_prev, u_controls])])
    data_target = np.vstack([data_target, x_state])

    if terminated or truncated:
        if truncated:
            print("-- truncated -- should not happen!")
        else:
           print("-- terminated -- goal state reached")
        x_state, info = env.reset()

env.close()
print("input data:", data_input.shape)
print("output data:", data_target.shape)

# Add nonlinear feature
x0 = data_input[:, 0:1]
X = np.hstack([data_input, np.cos(3 * x0)])
y = data_target

# Split into train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate
mse = mean_squared_error(y_test, y_pred)
print("Mean Squared Error:", mse)

