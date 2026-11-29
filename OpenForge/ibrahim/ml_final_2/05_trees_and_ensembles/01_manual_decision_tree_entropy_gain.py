# Manual tree nodes, prediction, entropy and information gain
import math
import pandas as pd

class Node:
    def __init__(self, node_type, label=None, feature=None):
        self.type = node_type
        self.label = label
        self.feature = feature
        self.branches = {}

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
        current = current.branches[example[current.feature]]
    return current.label

print(predict(root, {"Attendance": "High", "Study": "High"}))
print(predict(root, {"Attendance": "Low", "Study": "High"}))

def entropy(labels):
    if len(labels) == 0:
        return 0.0
    counts = pd.Series(labels).value_counts()
    total = len(labels)
    return -sum((count/total) * math.log2(count/total) for count in counts)

def information_gain(data, feature, target):
    parent = entropy(data[target])
    child = 0.0
    for value in data[feature].unique():
        subset = data[data[feature] == value]
        child += len(subset) / len(data) * entropy(subset[target])
    return parent - child

data = pd.DataFrame({
    "Assignment": ["Good","Good","Good","Good","Bad","Bad","Bad","Bad"],
    "Quiz": ["Good","Good","Bad","Bad","Good","Good","Bad","Bad"],
    "Result": ["Pass","Pass","Pass","Fail","Fail","Fail","Fail","Pass"]
})
print("Entropy:", entropy(data["Result"]))
print("Assignment gain:", information_gain(data, "Assignment", "Result"))
print("Quiz gain:", information_gain(data, "Quiz", "Result"))
