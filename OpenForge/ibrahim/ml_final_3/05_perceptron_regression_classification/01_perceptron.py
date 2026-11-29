from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Perceptron
from sklearn.metrics import accuracy_score,confusion_matrix
d=load_iris(); mask=d.target<2; X,y=d.data[mask],d.target[mask]
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
m=make_pipeline(StandardScaler(),Perceptron(max_iter=1000,random_state=42)); m.fit(Xtr,ytr); p=m.predict(Xte)
print("Accuracy",accuracy_score(yte,p)); print(confusion_matrix(yte,p))
