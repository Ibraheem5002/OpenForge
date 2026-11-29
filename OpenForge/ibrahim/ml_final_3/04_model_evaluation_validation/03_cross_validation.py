from sklearn.datasets import load_iris
from sklearn.model_selection import StratifiedKFold,cross_val_score
from sklearn.ensemble import RandomForestClassifier
d=load_iris(); cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
s=cross_val_score(RandomForestClassifier(random_state=42),d.data,d.target,cv=cv)
print("Fold scores",s); print("Mean",s.mean())
