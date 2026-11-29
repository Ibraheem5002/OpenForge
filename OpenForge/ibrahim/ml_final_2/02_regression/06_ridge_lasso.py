# Ridge uses L2 regularization; Lasso uses L1 regularization.
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, Lasso
from sklearn.metrics import mean_squared_error, r2_score

X, y = make_regression(n_samples=200, n_features=8, noise=15, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

for name, estimator in [
    ("Ridge", Ridge(alpha=1.0)),
    ("Lasso", Lasso(alpha=1.0, max_iter=10000))
]:
    model = make_pipeline(StandardScaler(), estimator)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    print(name, "MSE:", mean_squared_error(y_test, pred),
          "R2:", r2_score(y_test, pred))
    print("Coefficients:", model[-1].coef_)
