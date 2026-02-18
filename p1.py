import networkx as nx
import random
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.cluster import KMeans, SpectralClustering
from sklearn.datasets import make_circles
import numpy as np

def ssbm(n, k, A, B):
    G = nx.Graph()
    G.add_nodes_from(range(n))
    communities = {}
    for v in range(n):
        communities[v] = random.randrange(k)
    
    for i in range(n):
        for j in range(i + 1, n):
            if communities[i] == communities[j]:
                if random.random() < A:
                    G.add_edge(i, j)
            else:
                if random.random() < B:
                    G.add_edge(i, j)
    return G, communities

def spring_view(G, title, pdf, node_color="lightgray", node_size=120, width=0.8):
    fig = plt.figure(figsize=(7, 6))
    pos1 = nx.spring_layout(G, seed=0)
    nx.draw_networkx(
        G, pos1,
        node_color=node_color,
        node_size=node_size,
        width=width,
        with_labels=False
    )
    plt.title(f"{title} — spring layout")
    plt.axis("off")
    plt.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)

def scatter_view(X, labels, title, pdf):
    fig = plt.figure(figsize=(7, 6))
    plt.scatter(X[:, 0], X[:, 1], c=labels, s=18)
    plt.title(title)
    plt.axis("equal")
    plt.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)
    
    
def main():
    #part a
    k=3
    seed=0
    G_ssbm, communities = ssbm(30, 3, 0.7, 0.1)
    nodes = sorted(G_ssbm.nodes())
    A_mat = nx.to_numpy_array(G_ssbm, nodelist=nodes, dtype=float)
    kmeans_labels = KMeans(n_clusters=3, n_init=20, random_state=0).fit_predict(A_mat)
    true_labels = np.array([communities[v] for v in nodes])
    spectral_labels = SpectralClustering(
        n_clusters=k,
        affinity="precomputed",
        assign_labels="kmeans",
        random_state=seed
    ).fit_predict(A_mat)

    with PdfPages("ssbm_clustering.pdf") as pdf:
        spring_view(G_ssbm, "SSBM — planted communities (true)", pdf, node_color=true_labels)
        spring_view(G_ssbm, "KMeans clustering", pdf, node_color=kmeans_labels)
        spring_view(G_ssbm, "SpectralClustering (sklearn)", pdf, node_color=spectral_labels)

    print("Saved ssbm_clustering.pdf")
    
    #b
    X, y_true = make_circles(
        n_samples=500,
        factor=0.5,
        noise=0.01,
        random_state=seed
    )
    k = 2
    kmeans_labels = KMeans(n_clusters=k, n_init=20, random_state=seed).fit_predict(X)
    spectral_labels = SpectralClustering(
        n_clusters=k,
        affinity="nearest_neighbors",
        n_neighbors=10,
        assign_labels="kmeans",
        random_state=seed
    ).fit_predict(X)
    
    with PdfPages("circle_clustering.pdf") as pdf:
        scatter_view(X, y_true, "Circle true clustering", pdf)
        scatter_view(X, kmeans_labels, "KMeans clustering", pdf)
        scatter_view(X, spectral_labels, "SpectralClustering (sklearn)", pdf)

    print("Saved circle_clustering.pdf")


if __name__ == "__main__":
    main()