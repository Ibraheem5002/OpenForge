# Perceptron implemented from scratch
# Labels must be -1 or +1.
import numpy as np

X = np.array([
    [1, 1],
    [2, 1],
    [1, 2],
    [4, 4],
    [5, 4],
    [4, 5]
], dtype=float)

y = np.array([-1, -1, -1, 1, 1, 1])

weights = np.zeros(X.shape[1])
bias = 0.0
learning_rate = 1.0
epochs = 20

for epoch in range(epochs):
    mistakes = 0
    for xi, target in zip(X, y):
        score = np.dot(weights, xi) + bias

        # Update only when y * score <= 0 (mistake or boundary).
        if target * score <= 0:
            weights = weights + learning_rate * target * xi
            bias = bias + learning_rate * target
            mistakes += 1

    print(f"Epoch {epoch + 1}: mistakes = {mistakes}")
    if mistakes == 0:
        break

def predict(x):
    score = np.dot(weights, x) + bias
    return 1 if score >= 0 else -1

print("Final weights:", weights)
print("Final bias:", bias)
print("Predictions:", [predict(row) for row in X])
print("Actual labels:", y.tolist())
