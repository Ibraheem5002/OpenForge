from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import BaggingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
d=load_iris(); Xtr,Xte,ytr,yte=train_test_split(d.data,d.target,test_size=.2,random_state=42,stratify=d.target)
m=BaggingClassifier(estimator=DecisionTreeClassifier(),n_estimators=50,random_state=42); m.fit(Xtr,ytr)
print("Bagging accuracy:",accuracy_score(yte,m.predict(Xte)))
