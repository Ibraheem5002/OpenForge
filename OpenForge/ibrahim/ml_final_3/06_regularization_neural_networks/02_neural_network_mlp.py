from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score,confusion_matrix
X,y=make_moons(n_samples=300,noise=.2,random_state=42); Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,random_state=42,stratify=y)
m=make_pipeline(StandardScaler(),MLPClassifier(hidden_layer_sizes=(8,4),max_iter=2000,random_state=42)); m.fit(Xtr,ytr); p=m.predict(Xte)
print('Accuracy',accuracy_score(yte,p)); print(confusion_matrix(yte,p))
