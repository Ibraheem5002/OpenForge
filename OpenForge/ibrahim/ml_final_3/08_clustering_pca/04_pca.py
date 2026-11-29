from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
d=load_iris(); X=StandardScaler().fit_transform(d.data); pca=PCA(n_components=2); reduced=pca.fit_transform(X)
print('Original shape',d.data.shape,'Reduced shape',reduced.shape); print('Explained variance',pca.explained_variance_ratio_)
plt.scatter(reduced[:,0],reduced[:,1],c=d.target); plt.xlabel('PC1'); plt.ylabel('PC2'); plt.show()
