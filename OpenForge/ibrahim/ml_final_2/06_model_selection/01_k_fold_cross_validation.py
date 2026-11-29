# K-fold cross-validation estimates performance across several splits
from sklearn.datasets import load_iris
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier

data = load_iris()
X, y = data.data, data.target

folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
model = DecisionTreeClassifier(random_state=42)
scores = cross_val_score(model, X, y, cv=folds, scoring="accuracy")

print("Fold scores:", scores)
print("Mean accuracy:", scores.mean())
