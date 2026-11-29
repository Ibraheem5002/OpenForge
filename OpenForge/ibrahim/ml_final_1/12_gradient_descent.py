# Gradient Descent for J(theta) = theta^2
# Update: theta_new = theta_old - learning_rate * gradient
theta = 4.0
learning_rate = 0.1
steps = 10

for step in range(steps):
    gradient = 2 * theta
    theta = theta - learning_rate * gradient
    loss = theta ** 2
    print(f"Step {step + 1}: theta = {theta:.4f}, loss = {loss:.4f}")
