from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

data=load_breast_cancer(); Xtr,Xte,ytr,yte=train_test_split(data.data,data.target,test_size=.2,random_state=42,stratify=data.target)
models={"KNN":make_pipeline(StandardScaler(),KNeighborsClassifier()),"SVM":make_pipeline(StandardScaler(),SVC()),"Tree":DecisionTreeClassifier(random_state=42),"Logistic":make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000))}
for name,m in models.items():
 m.fit(Xtr,ytr); print(name,accuracy_score(yte,m.predict(Xte)))
