"""Convert results/*.csv to LaTeX table rows."""
import pandas as pd

def main_table(path="results/main_comparison.csv"):
    df = pd.read_csv(path)
    agg = df.groupby("method").agg(
        TSTR_mean=("TSTR", "mean"), TSTR_std=("TSTR", "std"),
        eps=("eps_used", "mean"), DCR=("DCR", "mean")).reset_index()
    for _, r in agg.iterrows():
        print(f"{r['method']} & {r['TSTR_mean']:.3f}$\\pm${r['TSTR_std']:.3f} "
              f"& {r['eps']:.2f} & --- & {r['DCR']:.3f} \\\\")

if __name__ == "__main__":
    main_table()