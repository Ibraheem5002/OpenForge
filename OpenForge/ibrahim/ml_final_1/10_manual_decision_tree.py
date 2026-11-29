# Manual decision tree structure, prediction, entropy and information gain
import math
import pandas as pd

class Node:
    def __init__(self, node_type, label=None, feature=None):
        self.type = node_type
        self.label = label
        self.feature = feature
        self.branches = {}

# Build a small example tree:
# Attendance Low -> Fail
# Attendance High -> check Study
# Study Low -> Fail; Study High -> Pass
fail_leaf = Node("leaf", label="Fail")
pass_leaf = Node("leaf", label="Pass")

study_node = Node("internal", feature="Study")
study_node.branches["Low"] = fail_leaf
study_node.branches["High"] = pass_leaf

root = Node("internal", feature="Attendance")
root.branches["Low"] = fail_leaf
root.branches["High"] = study_node

def predict(tree, example):
    current = tree
    while current.type != "leaf":
        feature_value = example[current.feature]
        current = current.branches[feature_value]
    return current.label

print("Prediction 1:", predict(root, {"Attendance": "High", "Study": "High"}))
print("Prediction 2:", predict(root, {"Attendance": "Low", "Study": "High"}))

def entropy(labels):
    if len(labels) == 0:
        return 0.0
    counts = pd.Series(labels).value_counts()
    total = len(labels)
    result = 0.0
    for count in counts:
        p = count / total
        result -= p * math.log2(p)
    return result

def information_gain(data, feature, target):
    parent_entropy = entropy(data[target])
    weighted_child_entropy = 0.0

    for value in data[feature].unique():
        subset = data[data[feature] == value]
        weight = len(subset) / len(data)
        weighted_child_entropy += weight * entropy(subset[target])

    return parent_entropy - weighted_child_entropy

data = pd.DataFrame({
    "Assignment": ["Good", "Good", "Good", "Good", "Bad", "Bad", "Bad", "Bad"],
    "Quiz": ["Good", "Good", "Bad", "Bad", "Good", "Good", "Bad", "Bad"],
    "Result": ["Pass", "Pass", "Pass", "Fail", "Fail", "Fail", "Fail", "Pass"]
})

print("Entropy:", entropy(data["Result"]))
print("Assignment information gain:", information_gain(data, "Assignment", "Result"))
print("Quiz information gain:", information_gain(data, "Quiz", "Result"))
