import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

PALETTE = {'legit': '#4C72B0', 'phish': '#DD8452', 'accent': '#55A868', 'grey': '#8C8C8C'}
STRONG_CORR = 0.5    # attribute pairs at least this correlated are drawn as dependent
TOP_ATTRIBUTES = 20  # more nodes than this makes the labels unreadable
GRAPH_COLORS = {'class': '#5B2A86', 'class_edge': '#4C72B0', 'pair_edge': '#9B6FD1', 'selected': '#7EA6E0'}

def mutual_information(x, y):
    # I(A; Class) in bits from the joint frequencies; unlike correlation it also catches
    # relations that are not a straight line. Rows with a missing value are left out.
    known = ~np.isnan(x)
    joint = pd.crosstab(x[known], y[known]).to_numpy() / known.sum()
    expected = joint.sum(axis=1, keepdims=True) * joint.sum(axis=0, keepdims=True)
    nonzero = joint > 0
    return float(np.sum(joint[nonzero] * np.log2(joint[nonzero] / expected[nonzero])))

def plot_feature_graph(X, y, path, selected):
    # X must already be discretized (MDLP bin codes), the same input Naive Bayes counts.
    # Naive Bayes as a Bayesian network: the class points to every attribute. Dashed lines join
    # attributes that are still correlated, which the independence assumption ignores.
    class_mi = pd.Series({c: mutual_information(X[c].to_numpy(dtype=float), np.asarray(y)) for c in X.columns})
    top = class_mi.sort_values(ascending=False).index[:TOP_ATTRIBUTES]
    names = list(selected) + [c for c in top if c not in selected]
    pair_corr = X[names].corr().abs()

    graph = nx.DiGraph()
    graph.add_edges_from(('target', c) for c in names)
    layout = nx.shell_layout(graph, nlist=[['target'], names])
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:] if pair_corr.loc[a, b] >= STRONG_CORR]

    fig, ax = plt.subplots(figsize=(14, 14))
    nx.draw_networkx_edges(graph, layout, ax=ax, width=1 + 8 * (class_mi[names] / class_mi.max()).to_numpy(),
                           edge_color=GRAPH_COLORS['class_edge'], alpha=0.6, arrowsize=12)
    nx.draw_networkx_edges(nx.Graph(pairs), layout, ax=ax, edgelist=pairs,
                           width=1 + 4 * np.array([pair_corr.loc[a, b] for a, b in pairs]),
                           edge_color=GRAPH_COLORS['pair_edge'], style='dashed')
    nx.draw_networkx_nodes(graph, layout, ax=ax, nodelist=['target'], node_color=GRAPH_COLORS['class'], node_size=3000)
    nx.draw_networkx_nodes(graph, layout, ax=ax, nodelist=names, edgecolors=PALETTE['grey'], node_size=900,
                           node_color=[GRAPH_COLORS['selected'] if c in selected else '#f2f2f2' for c in names])
    nx.draw_networkx_labels(graph, layout, ax=ax, font_size=8,
                            labels={c: f'{c}\nMI={class_mi[c]:.3f}' for c in names})
    nx.draw_networkx_labels(graph, layout, ax=ax, labels={'target': 'target'}, font_size=10, font_color='white')
    ax.set_title('Blue arrow: class -> attribute, thicker = higher mutual information (MI) with the class\n'
                 f'Purple dashed: attribute pairs with |correlation| >= {STRONG_CORR}, light blue: attributes the model uses', fontsize=12)
    ax.axis('off')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
PALETTE = {'legit': '#4C72B0', 'phish': '#DD8452', 'accent': '#55A868', 'grey': '#8C8C8C'}
