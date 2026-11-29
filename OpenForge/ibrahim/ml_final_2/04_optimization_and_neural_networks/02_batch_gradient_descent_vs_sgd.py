# One update with batch gradient descent vs stochastic gradient descent
theta = 3.0
learning_rate = 0.1

full_dataset_gradient = 6.0
one_example_gradient = 2.0

batch_theta = theta - learning_rate * full_dataset_gradient
sgd_theta = theta - learning_rate * one_example_gradient

print("Batch GD updated parameter:", batch_theta)
print("SGD updated parameter:", sgd_theta)
