"""Sampling parameters, pricing them, and converting to implied-vol labels.

generate_dataset is the only place theta gets rejected (either because it fails
the Feller condition, or because implied_vol couldn't converge on some cell) -
everything downstream assumes a clean (theta, iv_grid) dataset with no NaNs.
"""
import numpy as np

from .grid import BOUNDS, MATURITIES, SPOT, RATE, DIV, strikes_for_spot
from .implied_vol import implied_vol
from .pricers import PRICERS, HestonPricer


def _sample_theta(model: str, rng: np.random.Generator) -> np.ndarray:
    """Draws one random parameter vector for `model` uniformly within its
    bounds, re-drawing (for Heston) until it satisfies the Feller
    condition, so training data never includes parameter sets that would
    make the variance process degenerate."""
    bounds = BOUNDS[model]
    theta = rng.uniform(bounds["low"], bounds["high"])
    if model == "heston":
        v0, kappa, theta_lr, sigma, rho = theta
        while not HestonPricer.feller_satisfied(v0, kappa, theta_lr, sigma, rho):
            theta = rng.uniform(bounds["low"], bounds["high"])
            v0, kappa, theta_lr, sigma, rho = theta
    return theta


def generate_dataset(model: str, n_samples: int, seed: int = 0, max_attempts_factor: int = 20):
    """Draws theta, prices it, inverts to implied vol, and keeps only samples
    where every one of the 88 cells converged. Returns (theta_raw, iv_grid):
    theta_raw shape (n_samples, n_params), iv_grid shape (n_samples, 8, 11).

    Raises if max_attempts_factor * n_samples draws aren't enough to fill the
    dataset - a sign the parameter box itself produces too many arbitrage-
    violating or non-convergent grids to be worth silently papering over.
    """
    rng = np.random.default_rng(seed)
    pricer = PRICERS[model]()
    strikes = strikes_for_spot(SPOT)

    thetas, ivs = [], []
    attempts = 0
    max_attempts = n_samples * max_attempts_factor

    while len(thetas) < n_samples and attempts < max_attempts:
        attempts += 1
        theta = _sample_theta(model, rng)
        prices = pricer.price_grid(theta)
        iv = implied_vol(prices, SPOT, strikes[None, :], MATURITIES[:, None], RATE, DIV)

        if np.isfinite(iv).all():
            thetas.append(theta)
            ivs.append(iv)

    if len(thetas) < n_samples:
        raise RuntimeError(
            f"only generated {len(thetas)}/{n_samples} valid '{model}' samples after "
            f"{attempts} attempts - parameter box may be producing too many "
            f"non-convergent implied-vol grids."
        )

    theta_raw = np.stack(thetas)
    iv_grid = np.stack(ivs)
    return theta_raw, iv_grid


def train_val_split(theta_raw: np.ndarray, iv_grid: np.ndarray, val_frac: float = 0.2, seed: int = 0):
    """Randomly splits a (theta, iv_grid) dataset into training and
    validation subsets, returning `((theta_train, iv_train), (theta_val,
    iv_val))`."""
    n = len(theta_raw)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_val = int(round(n * val_frac))
    val_idx, train_idx = idx[:n_val], idx[n_val:]
    return (theta_raw[train_idx], iv_grid[train_idx]), (theta_raw[val_idx], iv_grid[val_idx])


class Scalers:
    """theta: feature-wise min-max to [-1, 1], fit on the TRAINING split only.
    iv: per-grid-cell mean/std (also training-split only) - one scalar per of
    the 88 cells, since different (T, k) cells have very different IV scales
    and spreads."""

    def __init__(self, theta_min, theta_max, iv_mean, iv_std):
        """Stores the fitted scaling statistics directly: per-parameter
        theta min/max and per-grid-cell IV mean/std."""
        self.theta_min = np.asarray(theta_min, dtype=float)
        self.theta_max = np.asarray(theta_max, dtype=float)
        self.iv_mean = np.asarray(iv_mean, dtype=float)   # (8, 11)
        self.iv_std = np.asarray(iv_std, dtype=float)      # (8, 11)

    @classmethod
    def fit(cls, theta_train: np.ndarray, iv_train: np.ndarray) -> "Scalers":
        """Computes scaling statistics from a training split: each theta
        component's min/max, and each IV grid cell's mean/std."""
        return cls(
            theta_min=theta_train.min(axis=0),
            theta_max=theta_train.max(axis=0),
            iv_mean=iv_train.mean(axis=0),
            iv_std=iv_train.std(axis=0),
        )

    def scale_theta(self, theta_raw: np.ndarray) -> np.ndarray:
        """Maps raw parameters into [-1, 1] using the fitted min/max."""
        span = np.where(self.theta_max > self.theta_min, self.theta_max - self.theta_min, 1.0)
        return 2.0 * (theta_raw - self.theta_min) / span - 1.0

    def unscale_theta(self, theta_scaled: np.ndarray) -> np.ndarray:
        """Inverts `scale_theta`, mapping [-1, 1] back to raw parameter
        units."""
        span = self.theta_max - self.theta_min
        return self.theta_min + (theta_scaled + 1.0) / 2.0 * span

    def scale_iv(self, iv_grid: np.ndarray) -> np.ndarray:
        """Standardizes an (8, 11) implied-vol grid to zero mean/unit
        variance per cell, using the fitted training statistics."""
        return (iv_grid - self.iv_mean) / np.where(self.iv_std > 1e-12, self.iv_std, 1.0)

    def unscale_iv(self, iv_scaled: np.ndarray) -> np.ndarray:
        """Inverts `scale_iv`, mapping standardized network output back to
        implied vol in real units."""
        return iv_scaled * self.iv_std + self.iv_mean

    def to_dict(self) -> dict:
        """Serializes the scaler's statistics to a plain dict, for saving
        inside a model checkpoint."""
        return dict(theta_min=self.theta_min, theta_max=self.theta_max,
                    iv_mean=self.iv_mean, iv_std=self.iv_std)

    @classmethod
    def from_dict(cls, d: dict) -> "Scalers":
        """Reconstructs a `Scalers` from the dict produced by `to_dict`."""
        return cls(d["theta_min"], d["theta_max"], d["iv_mean"], d["iv_std"])
