# Confusion matrix, accuracy, precision, recall and F1
from sklearn.metrics import (
    confusion_matrix, ConfusionMatrixDisplay,
    accuracy_score, precision_score, recall_score, f1_score
)
import matplotlib.pyplot as plt

# 0 = Fail, 1 = Pass
y_actual = [0, 0, 1, 1, 1, 0, 1, 0]
y_predicted = [0, 1, 1, 1, 0, 0, 1, 0]

cm = confusion_matrix(y_actual, y_predicted, labels=[0, 1])
print("Confusion matrix:\n", cm)
print("Accuracy:", accuracy_score(y_actual, y_predicted))
print("Precision:", precision_score(y_actual, y_predicted, zero_division=0))
print("Recall:", recall_score(y_actual, y_predicted, zero_division=0))
print("F1:", f1_score(y_actual, y_predicted, zero_division=0))

ConfusionMatrixDisplay(cm, display_labels=["Fail", "Pass"]).plot()
plt.show()
