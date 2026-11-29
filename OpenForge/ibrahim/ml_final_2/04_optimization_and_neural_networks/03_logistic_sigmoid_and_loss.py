# Sigmoid, binary cross-entropy and one logistic-regression gradient update
import math

def sigmoid(a):
    return 1 / (1 + math.exp(-a))

def binary_cross_entropy(y, probability):
    eps = 1e-12
    p = min(max(probability, eps), 1 - eps)
    return -(y * math.log(p) + (1 - y) * math.log(1 - p))

x, theta, bias, y = 2.0, 0.0, 0.0, 1
learning_rate = 0.1

score = theta * x + bias
h = sigmoid(score)
loss = binary_cross_entropy(y, h)

error = h - y
weight_gradient = error * x
bias_gradient = error

theta = theta - learning_rate * weight_gradient
bias = bias - learning_rate * bias_gradient

print("Probability:", h)
print("Binary cross-entropy:", loss)
print("Updated weight:", theta)
print("Updated bias:", bias)
