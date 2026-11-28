"""TSTR utility, DCR privacy proxy, and downstream evaluation."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, f1_score
from sklearn.neighbors import NearestNeighbors

def downstream_model(seed=42):
    return LogisticRegression(max_iter=500, random_state=seed)

def tstr_auc(S, y_s, X_val, y_val, seed=42):
    model = downstream_model(seed)
    if len(np.unique(y_s)) < 2:
        return float("nan")
    model.fit(S, y_s)
    proba = model.predict_proba(X_val)[:, 1]
    return float(roc_auc_score(y_val, proba))

def tstr_f1(S, y_s, X_val, y_val, seed=42):
    model = downstream_model(seed)
    model.fit(S, y_s)
    pred = model.predict(X_val)
    return float(f1_score(y_val, pred, average="weighted"))

def dcr_5pct(S_real, S_syn):
    """5th percentile distance to closest record (privacy proxy)."""
    if len(S_real) < 2 or len(S_syn) < 2:
        return float("nan")
    nn = NearestNeighbors(n_neighbors=1).fit(S_real)
    dist, _ = nn.kneighbors(S_syn)
    return float(np.percentile(dist.ravel(), 5))