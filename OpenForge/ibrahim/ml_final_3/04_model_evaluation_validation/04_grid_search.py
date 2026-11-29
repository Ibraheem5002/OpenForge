from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split,GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
d=load_iris(); Xtr,Xte,ytr,yte=train_test_split(d.data,d.target,test_size=.2,random_state=42,stratify=d.target)
g=GridSearchCV(RandomForestClassifier(random_state=42),{"n_estimators":[50,100],"max_depth":[2,4,None]},cv=5)
g.fit(Xtr,ytr); print("Best params",g.best_params_); print("CV score",g.best_score_); print("Test accuracy",accuracy_score(yte,g.predict(Xte)))
