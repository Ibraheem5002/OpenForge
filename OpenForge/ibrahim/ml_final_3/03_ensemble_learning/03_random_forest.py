from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,confusion_matrix
d=load_breast_cancer(); Xtr,Xte,ytr,yte=train_test_split(d.data,d.target,test_size=.2,random_state=42,stratify=d.target)
m=RandomForestClassifier(n_estimators=100,random_state=42); m.fit(Xtr,ytr); p=m.predict(Xte)
print("Accuracy:",accuracy_score(yte,p)); print(confusion_matrix(yte,p))
print(sorted(zip(d.feature_names,m.feature_importances_),key=lambda x:x[1],reverse=True)[:5])
