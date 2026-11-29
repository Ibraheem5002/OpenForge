from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
d=load_iris(); Xtr,Xte,ytr,yte=train_test_split(d.data,d.target,test_size=.2,random_state=42,stratify=d.target)
models={'Logistic':make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)),'KNN':make_pipeline(StandardScaler(),KNeighborsClassifier()),'SVM':make_pipeline(StandardScaler(),SVC()),'Decision Tree':DecisionTreeClassifier()}
for n,m in models.items(): m.fit(Xtr,ytr); print(n,accuracy_score(yte,m.predict(Xte)))
