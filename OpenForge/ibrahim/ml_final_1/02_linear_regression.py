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

predicted = model.predict(X)
print("Predicted marks for 6 hours:", model.predict(pd.DataFrame({"Hours": [6]}))[0])
print("Slope:", model.coef_[0])
print("Intercept:", model.intercept_)
print("MAE:", mean_absolute_error(y, predicted))
print("MSE:", mean_squared_error(y, predicted))
print("R2:", r2_score(y, predicted))

plt.scatter(X["Hours"], y, label="Actual data")
plt.plot(X["Hours"], predicted, linewidth=2, label="Regression line")
plt.xlabel("Hours Studied")
plt.ylabel("Marks")
plt.title("Simple Linear Regression")
plt.legend()
plt.show()
