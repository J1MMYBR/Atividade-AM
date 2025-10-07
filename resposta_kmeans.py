import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, confusion_matrix

def main():
    iris = load_iris()
    X = iris.data.astype(float)
    y = iris.target
    Xs = StandardScaler().fit_transform(X)

    ks = list(range(2, 9))
    inertias, sils = [], []
    for k in ks:
        km = KMeans(n_clusters=k, random_state=42)
        lab = km.fit_predict(Xs)
        inertias.append(km.inertia_)
        sils.append(silhouette_score(Xs, lab))

    plt.figure()
    plt.plot(ks, inertias, marker='o')
    plt.xlabel("k"); plt.ylabel("Inércia (SSE)"); plt.title("Método do Cotovelo – Iris")
    plt.tight_layout(); plt.savefig("kmeans_cotovelo.png"); plt.close()

    plt.figure()
    plt.plot(ks, sils, marker='o')
    plt.xlabel("k"); plt.ylabel("Silhueta média"); plt.title("Silhouette – Iris")
    plt.tight_layout(); plt.savefig("kmeans_silhouette.png"); plt.close()

    k = 3
    km = KMeans(n_clusters=k, random_state=42)
    labels = km.fit_predict(Xs)
    sil = silhouette_score(Xs, labels)
    centers = StandardScaler().fit(X).inverse_transform(km.cluster_centers_)  # recompute scaler for inverse

    print("=== K-Means / Iris ===")
    print("Silhouette (k=3):", round(sil, 4))
    print(pd.DataFrame(centers, columns=iris.feature_names))
    print(confusion_matrix(y, labels))

if __name__ == "__main__":
    main()
