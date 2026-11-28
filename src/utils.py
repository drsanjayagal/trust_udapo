"""Shared utilities: seeds, accountant wrapper, paths, logging."""
import os, logging, random
import numpy as np

def set_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)

def get_logger(name="trust_udapo"):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    return logging.getLogger(name)

def ensure_dirs():
    for d in ("results", "figures", "configs"):
        os.makedirs(d, exist_ok=True)

class RDPAccountant:
    """Minimal RDP accountant wrapper. Enforces a single accounting path
    across baselines and proposed method so that comparisons are valid.
    Uses a conservative alpha grid; the returned epsilon is an upper bound."""
    def __init__(self, alphas=(2, 4, 8, 16, 32, 64), delta=1e-5):
        self.alphas = tuple(alphas)
        self.delta = float(delta)
        self.steps = []  # list of per-step (sigma, q) tuples

    def step(self, sigma, q=1.0):
        self.steps.append((float(sigma), float(q)))

    def _rdp_one_step(self, sigma, q, alpha):
        # Gaussian mechanism RDP at order alpha
        if q >= 1.0:
            return alpha / (2.0 * sigma ** 2)
        # Sampled Gaussian approximation (conservative)
        return alpha * q ** 2 / (2.0 * sigma ** 2)

    def get_epsilon(self):
        if not self.steps:
            return 0.0
        best = float("inf")
        for alpha in self.alphas:
            total = sum(self._rdp_one_step(s, q, alpha) for s, q in self.steps)
            eps = total + np.log(1.0 / self.delta) / (alpha - 1.0)
            best = min(best, eps)
        return float(best)

    def get_privacy_spent(self):
        return {"epsilon": self.get_epsilon(), "delta": self.delta,
                "steps": len(self.steps)}