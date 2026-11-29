# Grid Search selects hyperparameters using cross-validation
from sklearn.datasets import load_iris
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

data = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.2, random_state=42, stratify=data.target
)
parameters = {
    "max_depth": [2, 3, 4, None],
    "criterion": ["gini", "entropy"]
}
search = GridSearchCV(
    DecisionTreeClassifier(random_state=42),
    parameters, cv=5, scoring="accuracy"
)
search.fit(X_train, y_train)

best_model = search.best_estimator_
print("Best parameters:", search.best_params_)
print("Best CV score:", search.best_score_)
print("Test accuracy:", accuracy_score(y_test, best_model.predict(X_test)))
