from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve,roc_auc_score
import matplotlib.pyplot as plt
d=load_breast_cancer(); Xtr,Xte,ytr,yte=train_test_split(d.data,d.target,test_size=.25,random_state=42,stratify=d.target)
m=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000)); m.fit(Xtr,ytr); prob=m.predict_proba(Xte)[:,1]
fpr,tpr,_=roc_curve(yte,prob); auc=roc_auc_score(yte,prob); print("AUC",auc)
plt.plot(fpr,tpr,label=f"AUC={auc:.3f}"); plt.plot([0,1],[0,1],'--'); plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate'); plt.legend(); plt.show()
