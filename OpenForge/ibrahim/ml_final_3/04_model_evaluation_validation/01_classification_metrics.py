from sklearn.metrics import confusion_matrix,ConfusionMatrixDisplay,accuracy_score,precision_score,recall_score,f1_score
import matplotlib.pyplot as plt
y=[0,0,1,1,1,0,1,0]; p=[0,1,1,1,0,0,1,0]
cm=confusion_matrix(y,p); print("Confusion matrix:\n",cm)
print("Accuracy",accuracy_score(y,p)); print("Precision",precision_score(y,p,zero_division=0)); print("Recall",recall_score(y,p,zero_division=0)); print("F1",f1_score(y,p,zero_division=0))
ConfusionMatrixDisplay(cm).plot(); plt.show()
