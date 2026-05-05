
#!/usr/bin/env python3
"""
deepwalk_dynamic.py
-------------------
Runs DeepWalk embeddings on each snapshot of a dynamic network.

Usage:
    python deepwalk_dynamic.py \
        --adj_file dyn_adj.npy \
        --num_walks 10 \
        --walk_length 40 \
        --window_size 5 \
        --epochs 5 \
        --emb_dim 64 \
        --workers 1 \
        --out_prefix deepwalk_dyn

Outputs:
    deepwalk_dyn_embeddings.npy   # shape (T, M, emb_dim)
Requires:
    networkx, gensim, numpy

"""


import argparse
import numpy as np
import networkx as nx
from gensim.models import Word2Vec
from tqdm import tqdm
import random
import yaml 


def load_config():
    parser = argparse.ArgumentParser(
        description="Simulate, fit, and evaluate dynamic directed network embeddings."
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="YAML config file specifying all arguments."
    )
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    # optional: tiny sanity checks here
    return cfg


def generate_random_walks(G, num_walks, walk_length):
    nodes = list(G.nodes())
    walks = []
    for _ in range(num_walks):
        random.shuffle(nodes)
        for node in nodes:
            walk = [str(node)]
            cur = node
            for _ in range(walk_length - 1):
                neighbors = list(G[cur])
                if neighbors:
                    cur = random.choice(neighbors)
                    walk.append(str(cur))
                else:
                    break
            walks.append(walk)
    return walks

def main():
    cfg = load_config()
    adj_file = cfg.get('adj_file', None)
    if adj_file is None:
        raise ValueError("adj_file must be specified in the config")
    
    
    # Load dynamic adjacency
    dyn_adj = np.load(adj_file)
    T, M, M2 = dyn_adj.shape
    if M != M2:
        raise ValueError(f"Adjacency must be square; got {M}×{M2}")

        

    # Load dynamic adjacency
    dyn_adj = np.load(adj_file)
    T, M, _ = dyn_adj.shape
    emb_dim = cfg.get('DW_latentD', 64)
    embeddings = np.zeros((T, M, emb_dim), dtype=float)

    
    
    num_walks = cfg.get('DW_num_walks', 10)
    walk_length = cfg.get('DW_walk_length', 40)
    window_size = cfg.get('DW_window_size', 5)
    epochs = cfg.get('DW_epochs', 5)
    workers = cfg.get('DW_workers', 1)
    out_prefix = cfg.get('DW_out_prefix', 'deepwalk')

    for t in range(T):
        A = dyn_adj[t]
        # build undirected graph
        G = nx.from_numpy_array(A, create_using=nx.Graph)
        # generate walks
        walks = generate_random_walks(G, num_walks, walk_length)
        # train skip-gram model
        model = Word2Vec(
            walks,
            vector_size=emb_dim,
            window=window_size,
            sg=1,
            workers=workers,
            min_count=0,
            epochs=epochs
        )
        # extract embeddings
        for node in range(M):
            embeddings[t, node, :] = model.wv[str(node)]

    # save
    out_file = f"{out_prefix}.npy"
    np.save(out_file, embeddings)
    print(f"Saved dynamic embeddings array to {out_file}")

if __name__ == '__main__':
    main()
