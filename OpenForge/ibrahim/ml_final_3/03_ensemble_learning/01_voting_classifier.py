from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
d=load_iris(); Xtr,Xte,ytr,yte=train_test_split(d.data,d.target,test_size=.2,random_state=42,stratify=d.target)
m=VotingClassifier([('lr',make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000))),('tree',DecisionTreeClassifier()),('knn',make_pipeline(StandardScaler(),KNeighborsClassifier()))])
m.fit(Xtr,ytr); print("Voting accuracy:",accuracy_score(yte,m.predict(Xte)))
