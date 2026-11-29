# Compare shallow and deep trees on held-out validation data
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

data = load_iris()
X_train, X_temp, y_train, y_temp = train_test_split(
    data.data, data.target, test_size=0.4, random_state=42, stratify=data.target
)
X_valid, X_test, y_valid, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
)

for depth in [1, 2, 3, 5, None]:
    model = DecisionTreeClassifier(max_depth=depth, random_state=42)
    model.fit(X_train, y_train)
    train_acc = accuracy_score(y_train, model.predict(X_train))
    valid_acc = accuracy_score(y_valid, model.predict(X_valid))
    print("Depth:", depth, "Train:", train_acc, "Validation:", valid_acc)

# After selecting settings using validation, evaluate the final model once on test data.
