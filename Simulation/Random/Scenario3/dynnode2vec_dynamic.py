
#!/usr/bin/env python3
"""
dynnode2vec_dynamic.py
-----------------------
Dynamic Node2Vec (DynNode2Vec) on a sequence of adjacency snapshots.

At each time t:
  - Generate random walks (Node2Vec without p/q biases).
  - Incrementally update a gensim Word2Vec model:
      - For t=0: build vocab & train from scratch.
      - For t>0: build vocab (update=True), then train further.

Outputs per timepoint embeddings: shape (T, M, emb_dim).

Usage:
    python dynnode2vec_dynamic.py \
        --adj_file dyn_adj.npy \
        --num_walks 10 \
        --walk_length 40 \
        --window_size 5 \
        --epochs 5 \
        --emb_dim 64 \
        --workers 1 \
        --out_prefix dynnode2vec_dyn
"""

import argparse
import numpy as np
import networkx as nx
import random
from gensim.models import Word2Vec
from tqdm import tqdm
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



def generate_walks(G, num_walks, walk_length):
    walks = []
    nodes = list(G.nodes())
    for _ in range(num_walks):
        random.shuffle(nodes)
        for node in nodes:
            walk = [str(node)]
            current = node
            for _ in range(walk_length - 1):
                neigh = list(G.neighbors(current))
                if not neigh:
                    break
                current = random.choice(neigh)
                walk.append(str(current))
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
    
    
    emb_dim = cfg.get('N2V_latentD', 6)
    
    
    # placeholder for embeddings
    embeddings = np.zeros((T, M, emb_dim), dtype=float)
    model = None
    num_walks = cfg.get('N2V_num_walks', 10)
    walk_length = cfg.get('N2V_walk_length', 40)
    window_size = cfg.get('N2V_window_size', 5)
    workers = cfg.get('N2V_workers', 1)
    epochs = cfg.get('N2V_epochs', 5)
    out_prefix = cfg.get('N2V_out_prefix')
    for t in range(T):
        A = dyn_adj[t]
        G = nx.from_numpy_array(A, create_using=nx.DiGraph)
        walks = generate_walks(G, num_walks, walk_length)

        if model is None:
            # initialize model on first snapshot
            model = Word2Vec(
                sentences=walks,
                vector_size=emb_dim,
                window=window_size,
                sg=1,
                hs=0,
                negative=5,
                min_count=0,
                workers=workers,
                epochs=epochs
            )
        else:
            # update vocab and train incrementally
            model.build_vocab(walks, update=True)
            model.train(walks,
                        total_examples=len(walks),
                        epochs=epochs)

        # extract embeddings
        for node in range(M):
            embeddings[t, node] = model.wv[str(node)]

        print(f"Completed dynnode2vec for t={t}/{T-1}")

    out_file = f"{out_prefix}.npy"
    np.save(out_file, embeddings)
    print(f"Saved dynamic embeddings to {out_file}")

if __name__ == '__main__':
    main()
