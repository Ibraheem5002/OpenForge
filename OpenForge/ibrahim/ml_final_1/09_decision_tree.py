# Decision Tree classification
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

X = [
    [1, 60], [2, 65], [3, 70], [4, 75],
    [5, 80], [6, 85], [7, 90], [8, 95],
    [2, 58], [4, 72], [6, 88], [8, 94]
]
y = [0, 0, 0, 1, 1, 1, 1, 1, 0, 1, 1, 1]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

model = DecisionTreeClassifier(
    criterion="gini",  # can also use "entropy" or "log_loss"
    max_depth=3,
    random_state=42
)
model.fit(X_train, y_train)
predictions = model.predict(X_test)

print("Predictions:", predictions)
print("Actual:", y_test)
print("Accuracy:", accuracy_score(y_test, predictions))
print("Confusion matrix:\n", confusion_matrix(y_test, predictions))
print(classification_report(y_test, predictions, zero_division=0))

plt.figure(figsize=(12, 7))
plot_tree(
    model,
    feature_names=["Study Hours", "Attendance"],
    class_names=["Fail", "Pass"],
    filled=True
)
plt.title("Decision Tree")
plt.show()
