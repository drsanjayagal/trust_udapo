"""Static and heuristic baselines."""
import numpy as np
from .local_synthesizers import generate_local
from .evaluate import tstr_auc, tstr_f1, dcr_5pct

def run_static(clients, val, test, eps_total, rounds, mode="uniform",
               task="binary", seed=42):
    K = len(clients)
    per_round = eps_total / rounds
    if mode == "uniform":
        alloc = np.full(K, per_round / K)
    else:
        sizes = np.array([len(c[1]) for c in clients], dtype=float)
        alloc = per_round * sizes / sizes.sum()
    S_all, y_all = [], []
    for t in range(rounds):
        local_S, local_y = [], []
        for k, (Xk, yk) in enumerate(clients):
            Sk = generate_local(Xk, yk, alloc[k], n_samples=max(len(yk), 50),
                                seed=seed + t * K + k)
            local_S.append(Sk)
            local_y.append(np.full(len(Sk), np.bincount(yk).argmax()))
        S_all = np.vstack(local_S)
        y_all = np.concatenate(local_y)
    Xt, yt = test
    U = tstr_auc(S_all, y_all, Xt, yt) if task == "binary" else \
        tstr_f1(S_all, y_all, Xt, yt)
    dcr = dcr_5pct(np.vstack([c[0] for c in clients]), S_all)
    return {"final_U": U, "dcr": dcr, "eps_used": float(eps_total)}