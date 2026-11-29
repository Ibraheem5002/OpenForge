# One forward pass through a tiny neural network (2 inputs, 2 hidden units, 1 output)
import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

x = np.array([1.0, 0.5])
W1 = np.array([[0.2, 0.4], [0.3, 0.1]])  # input-to-hidden weights
b1 = np.array([0.1, 0.1])
W2 = np.array([[0.7], [0.6]])           # hidden-to-output weights
b2 = np.array([0.2])

hidden_input = x @ W1 + b1
hidden_output = sigmoid(hidden_input)
output_input = hidden_output @ W2 + b2
prediction = sigmoid(output_input)

print("Hidden layer input:", hidden_input)
print("Hidden layer output:", hidden_output)
print("Output layer input:", output_input)
print("Network prediction:", prediction[0])
