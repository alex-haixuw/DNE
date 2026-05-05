import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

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



class LINE(nn.Module):
    def __init__(self, num_nodes: int, emb_dim: int):
        super().__init__()
        self.emb_src = nn.Embedding(num_nodes, emb_dim)
        self.emb_dst = nn.Embedding(num_nodes, emb_dim)
        nn.init.xavier_uniform_(self.emb_src.weight)
        nn.init.xavier_uniform_(self.emb_dst.weight)

    def forward(self, src, dst, neg):
        v_src = self.emb_src(src)            # (B, D)
        v_dst = self.emb_dst(dst)            # (B, D)
        pos_score = torch.sum(v_src * v_dst, dim=1)   # (B,)
        pos_loss  = -F.logsigmoid(pos_score).mean()

        neg_dst   = self.emb_dst(neg)        # (B, K, D)
        neg_score = torch.bmm(neg_dst, v_src.unsqueeze(2)).squeeze(2)  # (B, K)
        neg_loss  = -F.logsigmoid(-neg_score).mean()

        return pos_loss + neg_loss

def build_sampling(adj):
    src, dst = np.where(adj > 0)
    weights  = adj[src, dst].astype(float)
    probs    = weights / weights.sum() if weights.sum() > 0 else np.ones_like(weights)/len(weights)
    deg      = adj.sum(axis=1)
    neg_dist = (deg ** 0.75)
    neg_dist = neg_dist / neg_dist.sum()
    return src, dst, probs, neg_dist

def train_line_snapshot(adj, emb_dim, epochs, batch_size, neg_samples, lr, device):
    M = adj.shape[0]
    src_all, dst_all, probs, neg_dist = build_sampling(adj)
    model = LINE(M, emb_dim).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)

    n_edges = len(src_all)
    for epoch in range(1, epochs+1):
        losses = []
        # sample batches
        for _ in range(max(1, n_edges // batch_size)):
            idx = np.random.choice(n_edges, size=batch_size, p=probs, replace=True)
            src = torch.tensor(src_all[idx], dtype=torch.long, device=device)
            dst = torch.tensor(dst_all[idx], dtype=torch.long, device=device)
            neg = np.random.choice(M, size=(batch_size, neg_samples), p=neg_dist)
            neg = torch.tensor(neg, dtype=torch.long, device=device)

            optimizer.zero_grad()
            loss = model(src, dst, neg)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        # optional: print per snapshot-per-epoch
        # print(f"Epoch {epoch}/{epochs}, loss={np.mean(losses):.4f}")

    src_emb = model.emb_src.weight.detach().cpu().numpy()  # (M, D)
    dst_emb = model.emb_dst.weight.detach().cpu().numpy()  # (M, D)
    return src_emb, dst_emb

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

    
    cpu = cfg.get('line_cpu',False)
    
    
    
    # Select device
    device = torch.device("cuda" if torch.cuda.is_available() and not cpu else "cpu")
    print(f"Using device: {device}")
    
    emb_dim = cfg.get('line_latentD', 6)
    
    # Prepare output arrays
    src_all = np.zeros((T, M, emb_dim), dtype=float)
    dst_all = np.zeros((T, M, emb_dim), dtype=float)

    epochs = cfg.get('line_epochs', 1000)
    neg_samples = cfg.get('line_neg_samples', 1000)
    lr = cfg.get('line_lr', 0.01)
    batch_size = cfg.get('line_batch_size', 10)
    out_prefix = cfg.get('line_out_prefix', 'LINE_emb')
    # Train LINE on each snapshot
    for t in range(T):
        adj_t = dyn_adj[t]
        s_emb, d_emb = train_line_snapshot(
            adj_t, emb_dim, epochs,
            batch_size, neg_samples,
            lr, device
        )
        src_all[t] = s_emb
        dst_all[t] = d_emb
        print(f"Completed snapshot {t+1}/{T}")

    # Save outputs
    np.save(f"{out_prefix}_tail.npy", src_all)
    np.save(f"{out_prefix}_head.npy", dst_all)
    print("Saved:", f"{out_prefix}_tail.npy", f"{out_prefix}_head.npy")

if __name__ == '__main__':
    main()
