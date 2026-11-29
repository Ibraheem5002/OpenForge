# Simple Linear Regression: one input feature
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.DataFrame({
    "Hours": [1, 2, 3, 4, 5, 6, 7, 8],
    "Marks": [35, 42, 50, 55, 63, 70, 76, 85]
})
X = df[["Hours"]]
y = df["Marks"]

model = LinearRegression()
model.fit(X, y)
predictions = model.predict(X)

print("Prediction for 6 hours:", model.predict(pd.DataFrame({"Hours": [6]}))[0])
print("Slope:", model.coef_[0])
print("Intercept:", model.intercept_)
print("MAE:", mean_absolute_error(y, predictions))
print("MSE:", mean_squared_error(y, predictions))
print("R2:", r2_score(y, predictions))

plt.scatter(X["Hours"], y, label="Actual")
plt.plot(X["Hours"], predictions, label="Regression line")
plt.xlabel("Hours")
plt.ylabel("Marks")
plt.legend()
plt.show()
