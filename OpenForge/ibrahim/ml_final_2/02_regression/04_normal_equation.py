# Linear regression using the normal equation
# theta = (X.T X)^(-1) X.T y
# pinv is safer than directly calculating an inverse.
import numpy as np

X = np.array([[1], [2], [3], [4], [5]], dtype=float)
y = np.array([3, 5, 7, 9, 11], dtype=float)

X_with_intercept = np.c_[np.ones(len(X)), X]
theta = np.linalg.pinv(X_with_intercept) @ y

print("Intercept:", theta[0])
print("Slope:", theta[1])
print("Predictions:", X_with_intercept @ theta)
