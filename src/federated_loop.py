"""Algorithm 1: Trust-UDAPO federated synthesis loop."""
import numpy as np
from .local_synthesizers import generate_local
from .orchestrator import TrustUDAPO
from .evaluate import tstr_auc, tstr_f1, dcr_5pct
from .trust_monitor import trust_scores

def run_federated(clients, val, test, eps_total, eps_max, rounds,
                  eta=1.0, delta_b=0.5, task="binary", seed=42):
    K = len(clients)
    orch = TrustUDAPO(K, eps_total, eps_max, eta=eta, delta_b=delta_b)
    trust = np.ones(K) / K
    U = 0.0
    S_all, y_all = [], []
    trajectory = []
    for t in range(rounds):
        alloc = orch.allocate(U, trust)
        if alloc.sum() <= 0:
            break
        local_S, local_y, local_means, norms = [], [], [], []
        for k, (Xk, yk) in enumerate(clients):
            if alloc[k] <= 0 or len(yk) < 10:
                continue
            n_syn = max(len(yk), 50)
            Sk = generate_local(Xk, yk, alloc[k], n_samples=n_syn, seed=seed + k)
            local_S.append(Sk)
            local_y.append(np.full(len(Sk), np.bincount(yk).argmax()))
            local_means.append(Xk.mean(axis=0))
            norms.append(float(np.linalg.norm(Xk.mean(axis=0))))
        if not local_S:
            break
        S_all = np.vstack(local_S)
        y_all = np.concatenate(local_y)
        global_mean = np.mean(np.vstack(local_means), axis=0)
        trust = trust_scores(local_means, global_mean, norms, prior=trust)
        Xv, yv = val
        U = tstr_auc(S_all, y_all, Xv, yv) if task == "binary" else \
            tstr_f1(S_all, y_all, Xv, yv)
        trajectory.append({"round": t + 1, "U": U,
                           "eps_alloc": alloc.tolist(),
                           "eps_used": float(orch.used.sum())})
    Xt, yt = test
    final_U = tstr_auc(S_all, y_all, Xt, yt) if task == "binary" else \
              tstr_f1(S_all, y_all, Xt, yt)
    dcr = dcr_5pct(np.vstack([c[0] for c in clients]), S_all)
    return {"final_U": final_U, "dcr": dcr, "trajectory": trajectory,
            "eps_used": float(orch.used.sum()), "synthetic": (S_all, y_all)}