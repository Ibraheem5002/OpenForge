# Perceptron learning algorithm from scratch.
# Labels are -1 and +1. Update only when a point is misclassified/on boundary.
import numpy as np

X = np.array([[1,1], [2,1], [1,2], [4,4], [5,4], [4,5]], dtype=float)
y = np.array([-1, -1, -1, 1, 1, 1])

weights = np.zeros(X.shape[1])
bias = 0.0
learning_rate = 1.0

for epoch in range(20):
    mistakes = 0
    for xi, target in zip(X, y):
        score = np.dot(weights, xi) + bias
        if target * score <= 0:
            weights += learning_rate * target * xi
            bias += learning_rate * target
            mistakes += 1
    print("Epoch", epoch + 1, "mistakes:", mistakes)
    if mistakes == 0:
        break

def predict(x):
    return 1 if np.dot(weights, x) + bias >= 0 else -1

print("Weights:", weights, "Bias:", bias)
print("Predictions:", [predict(row) for row in X])
