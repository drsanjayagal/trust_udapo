"""Sensitivity sweep S1 (total budget) x S2 (Dirichlet alpha). Produces
results/sensitivity.csv for generate_figures.py."""
import os, csv
from .data_preprocessing import prepare_dataset
from .federated_loop import run_federated
from .utils import ensure_dirs

def run_sensitivity(dataset_name="adult", eps_grid=(1.0, 3.0, 5.0, 8.0, 10.0),
                    alpha_grid=(0.1, 0.5, 1.0), rounds=5, seed=42):
    ensure_dirs()
    rows = []
    for eps in eps_grid:
        for alpha in alpha_grid:
            ds = prepare_dataset(dataset_name, n_clients=5, alpha=alpha,
                                 seed=seed)
            out = run_federated(ds["clients"], ds["val"], ds["test"],
                                eps_total=eps, eps_max=eps,
                                rounds=rounds, seed=seed)
            rows.append({"eps_total": eps, "alpha": alpha,
                         "TSTR": out["final_U"], "DCR": out["dcr"],
                         "eps_used": out["eps_used"]})
    with open("results/sensitivity.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["eps_total", "alpha", "TSTR",
                                          "DCR", "eps_used"])
        w.writeheader(); w.writerows(rows)
    return rows