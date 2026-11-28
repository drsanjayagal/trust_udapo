"""Runs all baselines and the proposed method; exports results/main_comparison.csv."""
import os, csv, numpy as np
from .federated_loop import run_federated
from .baselines import run_static

def compare(dataset_dict, eps_total=5.0, rounds=5, seeds=(42, 123, 456)):
    rows = []
    for seed in seeds:
        for name, fn in [("static-uniform",
                          lambda: run_static(dataset_dict["clients"],
                                             dataset_dict["val"],
                                             dataset_dict["test"],
                                             eps_total, rounds,
                                             mode="uniform", seed=seed)),
                         ("static-proportional",
                          lambda: run_static(dataset_dict["clients"],
                                             dataset_dict["val"],
                                             dataset_dict["test"],
                                             eps_total, rounds,
                                             mode="proportional", seed=seed)),
                         ("trust-udapo",
                          lambda: run_federated(dataset_dict["clients"],
                                                dataset_dict["val"],
                                                dataset_dict["test"],
                                                eps_total, eps_max=eps_total,
                                                rounds=rounds, seed=seed))]:
            out = fn()
            rows.append({"method": name, "seed": seed,
                         "TSTR": out["final_U"], "DCR": out["dcr"],
                         "eps_used": out["eps_used"]})
    os.makedirs("results", exist_ok=True)
    with open("results/main_comparison.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["method", "seed", "TSTR", "DCR",
                                          "eps_used"])
        w.writeheader(); w.writerows(rows)
    return rows