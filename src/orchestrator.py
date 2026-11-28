"""Trust-UDAPO budget allocation rule (Sec. 4.3 of main.tex)."""
import numpy as np

class TrustUDAPO:
    def __init__(self, n_clients, eps_total, eps_max, eta=1.0, tau=1e-3,
                 delta_b=0.5, utility_threshold=0.0):
        self.K = n_clients
        self.eps_total = float(eps_total)
        self.eps_max = float(eps_max)
        self.eta = float(eta)
        self.tau = float(tau)
        self.delta_b = float(delta_b)
        self.utility_threshold = float(utility_threshold)
        self.used = np.zeros(self.K)
        self.history_U = []

    def remaining_total(self):
        return self.eps_total - self.used.sum()

    def allocate(self, U_t, trust):
        """Return next-round epsilon vector."""
        self.history_U.append(U_t)
        if len(self.history_U) < 2:
            dU_hat = 0.0
        else:
            w = min(3, len(self.history_U))
            recent = np.diff(self.history_U[-w:])
            dU_hat = float(np.mean(recent))
        rem_total = self.remaining_total()
        if rem_total <= 0:
            return np.zeros(self.K)
        delta_b_t = min(self.delta_b, rem_total)
        if dU_hat <= self.utility_threshold:
            delta_b_t = min(delta_b_t, self.delta_b * 0.5)
        rem_client = np.maximum(self.eps_max - self.used, 0.0)
        phi = np.sqrt(rem_client + self.tau)
        weights = trust * np.exp(self.eta * dU_hat) * phi
        if weights.sum() <= 0:
            weights = np.ones(self.K)
        alloc = weights / weights.sum() * delta_b_t
        alloc = np.minimum(alloc, rem_client)
        self.used += alloc
        return alloc