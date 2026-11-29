# Gradient descent for J(theta) = theta^2
theta = 4.0
learning_rate = 0.1

for step in range(10):
    gradient = 2 * theta
    theta = theta - learning_rate * gradient
    print(f"Step {step + 1}: theta={theta:.4f}, loss={theta**2:.4f}")
