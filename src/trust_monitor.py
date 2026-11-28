"""Observable trust signals: cosine consistency and update-norm z-score."""
import numpy as np

def cosine_consistency(local_means, global_mean):
    scores = []
    gm = global_mean.ravel()
    for lm in local_means:
        lm = lm.ravel()
        denom = (np.linalg.norm(lm) * np.linalg.norm(gm)) + 1e-12
        scores.append(float(np.dot(lm, gm) / denom))
    return np.array(scores)

def update_norm_zscore(norms):
    norms = np.asarray(norms, dtype=float)
    mu, sd = norms.mean(), norms.std() + 1e-12
    return (norms - mu) / sd

def trust_scores(local_means, global_mean, norms, prior=None, beta=0.5):
    cos = cosine_consistency(local_means, global_mean)
    z = update_norm_zscore(norms)
    anomaly = 1.0 / (1.0 + np.exp(z))  # low for large norms
    raw = beta * (cos - cos.min()) / (cos.ptp() + 1e-12) + (1 - beta) * anomaly
    raw = np.clip(raw, 1e-3, None)
    if prior is None:
        return raw / raw.sum()
    return prior * raw / (prior * raw).sum()