import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, confusion_matrix

def main():
    iris = load_iris()
    X = iris.data.astype(float); y = iris.target
    Xs = StandardScaler().fit_transform(X)

    model = AgglomerativeClustering(n_clusters=3, linkage="ward")
    labels = model.fit_predict(Xs)
    sil = silhouette_score(Xs, labels)

    X2 = PCA(n_components=2, random_state=42).fit_transform(Xs)
    plt.figure()
    plt.scatter(X2[:,0], X2[:,1], s=24)
    plt.title("Hierarchical (ward, k=3) – Iris (PCA 2D)")
    plt.xlabel("PC1"); plt.ylabel("PC2")
    plt.tight_layout(); plt.savefig("hierarchical_scatter.png"); plt.close()

    print("=== Hierarchical / Iris ===")
    print("Silhouette (k=3):", round(sil, 4))
    print(confusion_matrix(y, labels))

if __name__ == "__main__":
    main()
