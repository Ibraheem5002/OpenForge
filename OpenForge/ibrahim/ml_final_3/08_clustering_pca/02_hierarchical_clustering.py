from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
d=load_iris(); X=StandardScaler().fit_transform(d.data); m=AgglomerativeClustering(n_clusters=3); labels=m.fit_predict(X)
print('Labels',labels); print('Silhouette',silhouette_score(X,labels))
