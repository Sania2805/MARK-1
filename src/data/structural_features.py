
import torch
import networkx as nx


def extract_structural_features(edge_index, num_nodes):
    """
    Extract five structural features for every node:

    1. Degree
    2. Betweenness Centrality
    3. Eigenvector Centrality
    4. Closeness Centrality
    5. Local Clustering Coefficient

    Returns:
        structural_features: [num_nodes, 5]
    """

    # 1. Construct undirected graph
    G = nx.Graph()
    G.add_nodes_from(range(num_nodes))

    edges = edge_index.t().cpu().tolist()
    G.add_edges_from(edges)

    # 2. Degree
    degree_dict = dict(G.degree())

    # 3. Betweenness Centrality
    betweenness_dict = nx.betweenness_centrality(
        G,
        normalized=True
    )

    # 4. Eigenvector Centrality
    eigenvector_dict = nx.eigenvector_centrality(
        G,
        max_iter=1000,
        tol=1e-6
    )

    # 5. Closeness Centrality
    closeness_dict = nx.closeness_centrality(G)

    # 6. Local Clustering Coefficient
    clustering_dict = nx.clustering(G)

    # 7. Convert dictionaries into tensors
    node_degree = torch.tensor(
        [degree_dict[i] for i in range(num_nodes)],
        dtype=torch.float32
    )

    betweenness = torch.tensor(
        [betweenness_dict[i] for i in range(num_nodes)],
        dtype=torch.float32
    )

    eigenvector = torch.tensor(
        [eigenvector_dict[i] for i in range(num_nodes)],
        dtype=torch.float32
    )

    closeness = torch.tensor(
        [closeness_dict[i] for i in range(num_nodes)],
        dtype=torch.float32
    )

    clustering = torch.tensor(
        [clustering_dict[i] for i in range(num_nodes)],
        dtype=torch.float32
    )

    # 8. Combine structural features
    structural_features = torch.stack(
        [
            node_degree,
            betweenness,
            eigenvector,
            closeness,
            clustering
        ],
        dim=1
    )

    print("\nStructural features extracted!")
    print("Structural feature shape:",
          structural_features.shape)

    print("Degree:", node_degree.shape)
    print("Betweenness:", betweenness.shape)
    print("Eigenvector:", eigenvector.shape)
    print("Closeness:", closeness.shape)
    print("Clustering:", clustering.shape)

    return structural_features
