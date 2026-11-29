# Polynomial Regression: creates powers of the input feature
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

X = np.array([1, 2, 3, 4, 5, 6, 7, 8]).reshape(-1, 1)
y = np.array([5, 9, 15, 23, 35, 49, 65, 85])

poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(X)

model = LinearRegression()
model.fit(X_poly, y)
predictions = model.predict(X_poly)

print("MSE:", mean_squared_error(y, predictions))

plt.scatter(X, y, label="Actual data")
plt.plot(X, predictions, linewidth=2, label="Polynomial fit")
plt.xlabel("Input")
plt.ylabel("Output")
plt.title("Polynomial Regression (degree 2)")
plt.legend()
plt.show()
