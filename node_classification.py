"""
Problem 4: node classification on Cora and Citeseer.

Baselines: DeepWalk (+ logistic regression) and a 2-layer GCN.
Metrics: accuracy and macro one-vs-rest AUC, mean +/- std over several seeds.

Setup:   pip install numpy pandas scikit-learn torch gensim
Run:     python node_classification.py
Output:  results.md
"""
import os
import tarfile
import urllib.request

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from gensim.models import Word2Vec
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

URL = "https://linqs-data.soe.ucsc.edu/public/lbc/{}.tgz"
SEEDS = [0, 1, 2, 3, 4]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------------------------------------------------- data
def load_dataset(name, root="data"):
    os.makedirs(root, exist_ok=True)
    folder = os.path.join(root, name)
    if not os.path.isdir(folder):
        tgz = os.path.join(root, name + ".tgz")
        if not os.path.exists(tgz):
            urllib.request.urlretrieve(URL.format(name), tgz)
        with tarfile.open(tgz) as t:
            t.extractall(root)
    content = pd.read_csv(os.path.join(folder, f"{name}.content"),
                          sep="\t", header=None, dtype=str)
    cites = pd.read_csv(os.path.join(folder, f"{name}.cites"),
                        sep="\t", header=None, dtype=str)
    ids = content[0].tolist()
    idx = {p: i for i, p in enumerate(ids)}
    X = content.iloc[:, 1:-1].astype(np.float32).values
    classes = sorted(content.iloc[:, -1].unique())
    y = content.iloc[:, -1].map({c: i for i, c in enumerate(classes)}).values
    n = len(ids)
    A = np.zeros((n, n), dtype=np.float32)
    for a, b in cites.values:
        if a in idx and b in idx and a != b: 
            A[idx[a], idx[b]] = A[idx[b], idx[a]] = 1.0
    return X, y, A


def make_split(y, seed):
    """40% train / 10% val / 50% test (stratified), like the Keras tutorial's 50% test."""
    all_idx = np.arange(len(y))
    rest, test = train_test_split(all_idx, test_size=0.5, stratify=y, random_state=seed)
    train, val = train_test_split(rest, test_size=0.2, stratify=y[rest], random_state=seed)
    return train, val, test


def macro_auc(y_true, proba):
    return roc_auc_score(y_true, proba, multi_class="ovr", average="macro")

# ---------------------------------------------------------------- DeepWalk
def deepwalk_embeddings(A, seed, dim=64, walks_per_node=10, walk_len=40, window=5):
    rng = np.random.default_rng(seed)
    nbrs = [np.nonzero(row)[0] for row in A]
    walks = []
    for _ in range(walks_per_node):
        for start in rng.permutation(len(A)):
            walk, cur = [str(start)], start
            for _ in range(walk_len - 1):
                if len(nbrs[cur]) == 0:
                    break
                cur = rng.choice(nbrs[cur])
                walk.append(str(cur))
            walks.append(walk)
    w2v = Word2Vec(walks, vector_size=dim, window=window, min_count=1, sg=1,
                   workers=4, epochs=5, seed=seed)
    return np.stack([w2v.wv[str(i)] for i in range(len(A))])


def run_deepwalk(A, y, split, seed):
    train, val, test = split
    Z = deepwalk_embeddings(A, seed)
    clf = LogisticRegression(max_iter=2000)
    clf.fit(Z[train], y[train])
    proba = clf.predict_proba(Z[test])
    return accuracy_score(y[test], proba.argmax(1)), macro_auc(y[test], proba)

# ---------------------------------------------------------------- GCN
def normalize_adj(A):
    A_hat = A + np.eye(len(A), dtype=np.float32)
    d = A_hat.sum(1)
    d_inv_sqrt = 1.0 / np.sqrt(d)
    return torch.tensor(A_hat * d_inv_sqrt[:, None] * d_inv_sqrt[None, :])


class GCN(nn.Module):
    def __init__(self, in_dim, hidden, n_classes, dropout=0.5):
        super().__init__()
        self.l1 = nn.Linear(in_dim, hidden)
        self.l2 = nn.Linear(hidden, n_classes)
        self.dropout = dropout

    def forward(self, X, A_norm):
        h = F.relu(A_norm @ self.l1(F.dropout(X, self.dropout, self.training)))
        return A_norm @ self.l2(F.dropout(h, self.dropout, self.training))


def run_gcn(X, A, y, split, seed, hidden=64, lr=0.01, wd=5e-4, epochs=200):
    torch.manual_seed(seed)
    train, val, test = split
    Xt = torch.tensor(X / np.maximum(X.sum(1, keepdims=True), 1)).to(DEVICE)
    At = normalize_adj(A).to(DEVICE)
    yt = torch.tensor(y).to(DEVICE)
    model = GCN(X.shape[1], hidden, int(y.max()) + 1).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    best_val, best_state = -1, None
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        loss = F.cross_entropy(model(Xt, At)[train], yt[train])
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            val_acc = (model(Xt, At)[val].argmax(1) == yt[val]).float().mean().item()
        if val_acc > best_val:
            best_val = val_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        proba = F.softmax(model(Xt, At)[test], dim=1).cpu().numpy()
    return accuracy_score(y[test], proba.argmax(1)), macro_auc(y[test], proba)

# ---------------------------------------------------------------- main
def main():
    rows = []
    for name in ["cora", "citeseer"]:
        X, y, A = load_dataset(name)
        print(f"{name}: {len(y)} nodes, {int(A.sum() // 2)} edges, "
              f"{X.shape[1]} features, {int(y.max()) + 1} classes")
        res = {"DeepWalk": [], "GCN": []}
        for seed in SEEDS:
            split = make_split(y, seed)
            res["DeepWalk"].append(run_deepwalk(A, y, split, seed))
            res["GCN"].append(run_gcn(X, A, y, split, seed))
            print(f"  seed {seed}: DeepWalk {res['DeepWalk'][-1]}  GCN {res['GCN'][-1]}")
        for method, vals in res.items():
            v = np.array(vals)
            rows.append((name, method, v[:, 0].mean(), v[:, 0].std(),
                         v[:, 1].mean(), v[:, 1].std()))

    lines = ["| Dataset | Method | Accuracy | AUC |", "|---|---|---|---|"]
    for d, m, a, asd, u, usd in rows:
        lines.append(f"| {d} | {m} | {a:.3f} ± {asd:.3f} | {u:.3f} ± {usd:.3f} |")
    table = "\n".join(lines)
    print("\n" + table)
    with open("results.md", "w") as f:
        f.write(table + "\n")


if __name__ == "__main__":
    main()