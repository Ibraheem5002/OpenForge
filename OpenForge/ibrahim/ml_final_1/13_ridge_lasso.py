# Ridge (L2) and Lasso (L1) regression
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge, Lasso
from sklearn.metrics import mean_squared_error, r2_score

X, y = make_regression(
    n_samples=200, n_features=8, noise=15, random_state=42
)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

models = {
    "Ridge (L2)": Ridge(alpha=1.0),
    "Lasso (L1)": Lasso(alpha=1.0, max_iter=10000)
}

for name, estimator in models.items():
    model = make_pipeline(StandardScaler(), estimator)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    print("\n", name)
    print("MSE:", mean_squared_error(y_test, predictions))
    print("R2:", r2_score(y_test, predictions))
    print("Coefficients:", model.named_steps[name.split()[0].lower()].coef_
          if name.startswith("Ridge") else model.named_steps["lasso"].coef_)
