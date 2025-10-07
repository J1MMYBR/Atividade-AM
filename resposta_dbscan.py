import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

def main():
    iris = load_iris()
    X = iris.data.astype(float)
    Xs = StandardScaler().fit_transform(X)

    eps = 0.6; min_samples = 5
    db = DBSCAN(eps=eps, min_samples=min_samples)
    labels = db.fit_predict(Xs)

    n_noise = int(np.sum(labels == -1))
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)

    sil = None
    uniq = set(labels)
    if len(uniq - {-1}) >= 2:
        mask = labels != -1
        sil = silhouette_score(Xs[mask], labels[mask])

    X2 = PCA(n_components=2, random_state=42).fit_transform(Xs)
    plt.figure()
    plt.scatter(X2[:,0], X2[:,1], s=24)
    plt.title(f"DBSCAN – eps={eps}, min_samples={min_samples} (PCA 2D)")
    plt.xlabel("PC1"); plt.ylabel("PC2")
    plt.tight_layout(); plt.savefig("dbscan_scatter.png"); plt.close()

    print("=== DBSCAN / Iris ===")
    print("Clusters:", n_clusters, "| Ruído:", n_noise)
    if sil is not None:
        print("Silhouette (sem ruído):", round(sil, 4))
    else:
        print("Silhouette não aplicável (menos de 2 clusters)")

if __name__ == "__main__":
    main()
