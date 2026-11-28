import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG = "figures"
os.makedirs(FIG, exist_ok=True)

DPI = 300

def fig_architecture():
    """Schematic - no data needed."""
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.axis("off")
    # ... boxes
    plt.savefig(f"{FIG}/fig1_architecture.png", dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close()

def fig_pareto():
    """Plot from results if available, otherwise illustrative placeholder."""
    path = "results/main_comparison.csv"
    if os.path.exists(path):
        import pandas as pd
        df = pd.read_csv(path)
        fig, ax = plt.subplots(figsize=(4.2, 3))
        for m, g in df.groupby("method"):
            ax.errorbar(g["eps_used"].mean(), g["TSTR"].mean(),
                        yerr=g["TSTR"].std(), fmt="o", capsize=3, label=m)
        ax.set_xlabel(r"Cumulative $\varepsilon$ used")
        ax.set_ylabel("TSTR-AUC")
        ax.legend(fontsize=7); ax.grid(alpha=0.3)
    else:
        # Illustrative placeholder - clearly labeled
        fig, ax = plt.subplots(figsize=(4.2, 3))
        methods = ["Static-uniform", "Static-proportional", "GetFed-style",
                   "FLAIM-style", "DP-FedTabDiff-style", "Trust-UDAPO"]
        eps = [5.0, 5.0, 4.5, 5.0, 5.0, 3.8]
        tstr = [0.75, 0.76, 0.77, 0.78, 0.79, 0.82]
        for m, e, t in zip(methods, eps, tstr):
            ax.scatter(e, t, s=40, label=m)
        ax.set_xlabel(r"Cumulative $\varepsilon$ used")
        ax.set_ylabel("TSTR-AUC")
        ax.set_title("ILLUSTRATIVE PLACEHOLDER - not experimental data", fontsize=7)
        ax.legend(fontsize=6, loc="lower right"); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{FIG}/fig4_pareto.png", dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close()