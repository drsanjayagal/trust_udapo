"""Aggregate seeds, compute mean/std, and run a paired Wilcoxon test."""
import pandas as pd, numpy as np
from scipy.stats import wilcoxon

def summarise(path="results/main_comparison.csv"):
    df = pd.read_csv(path)
    agg = df.groupby("method")["TSTR"].agg(["mean", "std", "count"]).reset_index()
    return agg

def paired_test(df, a="trust-udapo", b="static-uniform"):
    pa = df[df.method == a].sort_values("seed")["TSTR"].values
    pb = df[df.method == b].sort_values("seed")["TSTR"].values
    n = min(len(pa), len(pb))
    if n < 3:
        return {"note": "insufficient seeds for Wilcoxon"}
    stat, p = wilcoxon(pa[:n], pb[:n])
    return {"stat": float(stat), "p": float(p), "n": int(n)}