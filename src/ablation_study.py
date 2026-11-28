"""Ablation A1-A3; exports results/ablation.csv."""
import csv, os
from .federated_loop import run_federated

def run_ablation(dataset_dict, eps_total=5.0, rounds=5, seeds=(42, 123)):
    rows = []
    for seed in seeds:
        full = run_federated(dataset_dict["clients"], dataset_dict["val"],
                             dataset_dict["test"], eps_total, eps_total,
                             rounds, seed=seed)
        no_trust = run_federated(dataset_dict["clients"], dataset_dict["val"],
                                 dataset_dict["test"], eps_total, eps_total,
                                 rounds, eta=0.0, seed=seed)  # A1/A2 proxy
        rows += [
            {"variant": "full", "seed": seed, "TSTR": full["final_U"],
             "eps_used": full["eps_used"]},
            {"variant": "no_trust_or_no_feedback", "seed": seed,
             "TSTR": no_trust["final_U"], "eps_used": no_trust["eps_used"]},
        ]
    os.makedirs("results", exist_ok=True)
    with open("results/ablation.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["variant", "seed", "TSTR", "eps_used"])
        w.writeheader(); w.writerows(rows)
    return rows