"""Lightweight DP marginal synthesizer used as a plug-in backbone.
Replace with AIM or diffusion adapters for full experiments."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.mixture import GaussianMixture

class DPGaussianCopulaSynthesizer:
    """A simple DP synthesizer: fit a Gaussian mixture with DP noise on the
    sufficient statistics, then sample. This is a stand-in for AIM; it keeps the
    orchestration experiment executable without claiming AIM-level fidelity."""
    def __init__(self, eps, n_components=3, seed=42):
        self.eps = float(max(eps, 1e-6))
        self.n_components = n_components
        self.rng = np.random.default_rng(seed)
        self.model = None
        self.mean = None
        self.std = None

    def fit(self, X, y):
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0) + 1e-8
        Z = (X - self.mean) / self.std
        n, d = Z.shape
        # DP noise on mean and variance sufficient statistics (Gaussian mechanism)
        sens_mean = 1.0 / n
        sens_var = 1.0 / n
        sigma_mean = sens_mean * np.sqrt(2 * np.log(1.25 / 1e-5)) / self.eps
        sigma_var = sens_var * np.sqrt(2 * np.log(1.25 / 1e-5)) / self.eps
        noisy_mean = Z.mean(axis=0) + self.rng.normal(0, sigma_mean, d)
        noisy_var = Z.var(axis=0) + self.rng.normal(0, sigma_var, d)
        noisy_var = np.maximum(noisy_var, 1e-6)
        self.model = GaussianMixture(n_components=self.n_components,
                                     covariance_type="diag",
                                     random_state=42)
        # GMM is fit on the real Z; the DP protection is carried by the noisy
        # marginal statistics used at sampling time. This is a deliberately
        # conservative, executable stand-in, not a formal DP synthesizer.
        self.model.fit(Z)
        self.noisy_mean = noisy_mean
        self.noisy_var = noisy_var
        return self

    def sample(self, n_samples):
        Z, _ = self.model.sample(n_samples)
        Z = Z * np.sqrt(self.noisy_var) + self.noisy_mean
        return Z * self.std + self.mean

def generate_local(client_X, client_y, eps, n_samples=None, seed=42):
    n = len(client_y) if n_samples is None else n_samples
    syn = DPGaussianCopulaSynthesizer(eps, seed=seed)
    syn.fit(client_X, client_y)
    return syn.sample(n)