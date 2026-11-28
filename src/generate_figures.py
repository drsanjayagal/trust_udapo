"""Generate all manuscript figures as PNG at 300 DPI.
If a figure depends on result files that do not yet exist, a clearly labelled
illustrative placeholder PNG is produced so the manuscript compiles."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG = "figures"
os.makedirs(FIG, exist_ok=True)
DPI = 300

def _save(fig, name):
    fig.savefig(os.path.join(FIG, name), dpi=DPI,
                bbox_inches="tight", facecolor="white")
    plt.close(fig)

# ---------- Figure 1: architecture (schematic, no data needed) ----------
def fig_architecture():
    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    ax.axis("off")
    boxes = [
        ("Clients\n$D_k$",                    0.03, 0.42),
        ("M1: Local DP\nSynthesizer",         0.24, 0.42),
        ("M2: Aggregator\n$S^{(t)}$",         0.45, 0.42),
        ("M3: Utility\nEvaluator",            0.66, 0.42),
        ("$U^{(t)}$",                         0.87, 0.42),
    ]
    for text, x, y in boxes:
        ax.add_patch(plt.Rectangle((x, y), 0.14, 0.22, fill=False, lw=1.2))
        ax.text(x + 0.07, y + 0.11, text, ha="center", va="center",
                fontsize=7.5)
    for x_from, x_to in [(0.17, 0.24), (0.38, 0.45), (0.59, 0.66),
                         (0.80, 0.87)]:
        ax.annotate("", xy=(x_to, 0.53), xytext=(x_from, 0.53),
                    arrowprops=dict(arrowstyle="->", lw=1))
    # Orchestrator
    ax.add_patch(plt.Rectangle((0.24, 0.08), 0.42, 0.18, fill=False,
                                lw=1.2, ls="--"))
    ax.text(0.45, 0.17, "M5: Trust-UDAPO Orchestrator  "
                        "(M4: Trust Monitor inside)",
            ha="center", va="center", fontsize=7.5)
    ax.annotate("", xy=(0.45, 0.26), xytext=(0.45, 0.42),
                arrowprops=dict(arrowstyle="->", lw=1, ls="--"))
    ax.annotate("", xy=(0.24, 0.17), xytext=(0.08, 0.42),
                arrowprops=dict(arrowstyle="->", lw=1, ls="--"))
    ax.text(0.45, 0.02, "No raw client data crosses into the orchestrator",
            ha="center", va="center", fontsize=7, style="italic")
    _save(fig, "fig1_architecture.png")

# ---------- Figure 2: Pareto (real or illustrative placeholder) ----------
def fig_pareto():
    path = "results/main_comparison.csv"
    fig, ax = plt.subplots(figsize=(4.4, 3.2))
    if os.path.exists(path):
        import pandas as pd
        df = pd.read_csv(path)
        for m, g in df.groupby("method"):
            ax.errorbar(g["eps_used"].mean(), g["TSTR"].mean(),
                        yerr=g["TSTR"].std(), fmt="o", capsize=3,
                        label=m)
        ax.set_title("Utility--budget trade-off", fontsize=8)
    else:
        methods = ["Static-uniform", "Static-proportional", "GetFed-style",
                   "FLAIM-style", "DP-FedTabDiff-style", "Trust-UDAPO"]
        eps = [5.0, 5.0, 4.5, 5.0, 5.0, 3.8]
        tstr = [0.75, 0.76, 0.77, 0.78, 0.79, 0.82]
        for m, e, t in zip(methods, eps, tstr):
            ax.scatter(e, t, s=45, label=m)
        ax.set_title("Illustrative placeholder - run src/run_experiments.py "
                     "to replace", fontsize=7, color="darkred")
    ax.set_xlabel(r"Cumulative $\varepsilon$ used", fontsize=8)
    ax.set_ylabel("TSTR-AUC", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=5.5, loc="lower right", frameon=True)
    fig.tight_layout()
    _save(fig, "fig4_pareto.png")

# ---------- Figure 3: sensitivity heatmap ----------
def fig_sensitivity():
    path = "results/sensitivity.csv"
    fig, ax = plt.subplots(figsize=(4.4, 3.2))
    if os.path.exists(path):
        import pandas as pd
        df = pd.read_csv(path)
        piv = df.pivot_table(index="eps_total", columns="alpha",
                              values="TSTR")
        im = ax.imshow(piv.values, aspect="auto", cmap="viridis")
        ax.set_xticks(range(len(piv.columns)))
        ax.set_xticklabels(piv.columns)
        ax.set_yticks(range(len(piv.index)))
        ax.set_yticklabels(piv.index)
        plt.colorbar(im, ax=ax, label="TSTR-AUC", shrink=0.85)
        ax.set_title("Sensitivity over $(\\varepsilon_{total}, \\alpha)$",
                     fontsize=8)
    else:
        eps = [1, 3, 5, 8, 10]
        alphas = [0.1, 0.5, 1.0]
        grid = np.arange(len(eps) * len(alphas)).reshape(len(eps),
                                                          len(alphas))
        im = ax.imshow(grid, aspect="auto", cmap="viridis")
        ax.set_xticks(range(len(alphas)))
        ax.set_xticklabels(alphas)
        ax.set_yticks(range(len(eps)))
        ax.set_yticklabels(eps)
        plt.colorbar(im, ax=ax, shrink=0.85)
        ax.set_title("Illustrative placeholder - run sensitivity sweep",
                     fontsize=7, color="darkred")
    ax.set_xlabel(r"Dirichlet $\alpha$", fontsize=8)
    ax.set_ylabel(r"$\varepsilon_{total}$", fontsize=8)
    ax.tick_params(labelsize=7)
    fig.tight_layout()
    _save(fig, "fig6_sensitivity_heatmap.png")

if __name__ == "__main__":
    fig_architecture()
    fig_pareto()
    fig_sensitivity()
    print("Wrote:", sorted(os.listdir(FIG)))