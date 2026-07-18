"""Dual-process model of anchoring bias (CS 6795 term project, Taeuk Kim)."""

import numpy as np

rng_global = np.random.default_rng(6795)


class AdjustmentModel:
    """Anchoring-and-adjustment: System 1 assimilation + System 2 serial
    adjustment with a satisficing stop and a capacity-dependent budget."""

    def __init__(self, anchor_weight=0.8, step=0.09, step_noise=0.06,
                 plaus_z=0.4, k_full=10, k_pressure=3):
        self.w = anchor_weight
        self.step = step
        self.step_noise = step_noise
        self.plaus_z = plaus_z
        self.k_full = k_full
        self.k_pressure = k_pressure

    def estimate(self, anchor, mu_prior, sigma_prior, pressure=False,
                 rng=None, return_path=False):
        rng = rng or rng_global
        k = self.k_pressure if pressure else self.k_full
        lo = mu_prior - self.plaus_z * sigma_prior
        hi = mu_prior + self.plaus_z * sigma_prior

        e = self.w * anchor + (1.0 - self.w) * mu_prior
        path = [e]
        for _ in range(k):
            if lo <= e <= hi:  # satisficing stop
                break
            e = e + self.step * (mu_prior - e) \
                + rng.normal(0.0, self.step_noise * sigma_prior)
            path.append(e)
        return (e, path) if return_path else e

    def simulate(self, anchor, mu_prior, sigma_prior, pressure=False,
                 n_agents=5000, prior_sd_between=None, rng=None):
        rng = rng or rng_global
        if prior_sd_between is None:
            prior_sd_between = 0.5 * sigma_prior
        priors = rng.normal(mu_prior, prior_sd_between, n_agents)
        return np.array([
            self.estimate(anchor, p, sigma_prior, pressure=pressure, rng=rng)
            for p in priors
        ])


class SelectiveAccessibilityModel:
    """Comparison model: the anchor biases evidence sampling (Mussweiler &
    Strack, 1999); no serial adjustment stage, so capacity-insensitive."""

    def __init__(self, access_bias=0.45, noise=0.15):
        self.b = access_bias
        self.noise = noise

    def estimate(self, anchor, mu_prior, sigma_prior, pressure=False, rng=None):
        rng = rng or rng_global
        mu_eff = mu_prior + self.b * (anchor - mu_prior)
        return mu_eff + rng.normal(0.0, self.noise * sigma_prior)

    def simulate(self, anchor, mu_prior, sigma_prior, pressure=False,
                 n_agents=5000, prior_sd_between=None, rng=None):
        rng = rng or rng_global
        if prior_sd_between is None:
            prior_sd_between = 0.5 * sigma_prior
        priors = rng.normal(mu_prior, prior_sd_between, n_agents)
        return np.array([
            self.estimate(anchor, p, sigma_prior, pressure=pressure, rng=rng)
            for p in priors
        ])


def anchoring_index(est_high, est_low, anchor_high, anchor_low):
    """Jacowitz & Kahneman (1995) anchoring index."""
    return (np.median(est_high) - np.median(est_low)) / (anchor_high - anchor_low)
