from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score,confusion_matrix
d=load_iris(); Xtr,Xte,ytr,yte=train_test_split(d.data,d.target,test_size=.2,random_state=42,stratify=d.target)
m=GaussianNB(); m.fit(Xtr,ytr); p=m.predict(Xte)
print('Accuracy',accuracy_score(yte,p)); print(confusion_matrix(yte,p)); print('Probabilities',m.predict_proba(Xte[:2]))
