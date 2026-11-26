"""Pricing backends behind one interface: price_grid(theta) -> (8, 11) call prices
on the fixed contract grid (src.grid). Each backend owns its own theta layout -
n_params and param_names below are the contract the rest of the pipeline relies on.
"""
import numpy as np

from .grid import MATURITIES, SPOT, RATE, DIV, strikes_for_spot
from .implied_vol import bs_call_price


class BSPricer:
    """Piecewise-constant term-structure Black-Scholes.

    theta = 8 per-bucket vols, one per maturity bucket (0, T1], (T1, T2], ...,
    (T7, T8] where T1..T8 = MATURITIES. This is a genuine term structure, not
    8 independent flat-vol surfaces: the effective flat BS vol used to price
    maturity T_i is the one that reproduces the same *total variance* as
    integrating the piecewise-constant instantaneous vol up to T_i:

        sigma_eff(T_i)^2 * T_i = sum_{k<=i} theta_k^2 * (T_k - T_{k-1})

    which is exact for a deterministic (time-only) local-vol model.
    """

    n_params = 8
    param_names = [f"sigma_{i}" for i in range(8)]

    def price_grid(self, theta: np.ndarray) -> np.ndarray:
        theta = np.asarray(theta, dtype=float)
        boundaries = np.concatenate([[0.0], MATURITIES])
        bucket_lengths = np.diff(boundaries)
        cum_var = np.cumsum(theta ** 2 * bucket_lengths)
        eff_vol = np.sqrt(cum_var / MATURITIES)       # (8,) effective flat vol per maturity

        strikes = strikes_for_spot(SPOT)               # (11,)
        return bs_call_price(
            SPOT, strikes[None, :], MATURITIES[:, None], RATE, DIV, eff_vol[:, None]
        )


def _heston_char_fn(u, T, kappa, theta, sigma, rho, v0, b, uj, r=0.0, S0=SPOT):
    """Heston characteristic function of ln(S_T), "little trap" form
    (Albrecher, Mayer, Schoutens, Tistaert 2007) - numerically stable for the
    long maturities/high vol-of-vol in our parameter box, unlike the original
    Heston (1993) formula which has a branch-cut discontinuity.

    (u, b) select which of the two Heston probabilities (P1: uj=0.5, b=kappa-rho*sigma;
    P2: uj=-0.5, b=kappa) this evaluates - see heston_call_price below.
    """
    iu = 1j * u
    d = np.sqrt((rho * sigma * iu - b) ** 2 - sigma ** 2 * (2 * uj * iu - u ** 2))
    c = (b - rho * sigma * iu - d) / (b - rho * sigma * iu + d)
    exp_dT = np.exp(-d * T)
    C = r * iu * T + (kappa * theta / sigma ** 2) * (
        (b - rho * sigma * iu - d) * T - 2 * np.log((1 - c * exp_dT) / (1 - c))
    )
    D = (b - rho * sigma * iu - d) / sigma ** 2 * ((1 - exp_dT) / (1 - c * exp_dT))
    return np.exp(C + D * v0 + iu * np.log(S0))


def _gauss_legendre_half_line(n: int = 160, u_max: float = 200.0):
    """Nodes/weights for integrating a smooth, rapidly-decaying function over
    [eps, u_max] - used for every Heston P1/P2 integral. Computed once and
    reused across strikes/maturities for a given theta (the integrand only
    depends on the strike through a cheap phase factor)."""
    nodes, weights = np.polynomial.legendre.leggauss(n)
    eps = 1e-8
    u = 0.5 * (u_max - eps) * nodes + 0.5 * (u_max + eps)
    w = 0.5 * (u_max - eps) * weights
    return u, w


_GL_NODES, _GL_WEIGHTS = _gauss_legendre_half_line()


def heston_call_price(v0, kappa, theta, sigma, rho, T, strikes, r=0.0, q=0.0, S0=SPOT):
    """Heston (1993) call price via the P1/P2 decomposition, each probability
    computed by Gauss-Legendre quadrature on the characteristic function
    (a "small characteristic-function pricer", per the project spec, as an
    alternative to the COS method). Vectorized over `strikes` for one T."""
    u, w = _GL_NODES, _GL_WEIGHTS
    b1, uj1 = kappa - rho * sigma, 0.5
    b2, uj2 = kappa, -0.5

    phi1 = _heston_char_fn(u, T, kappa, theta, sigma, rho, v0, b1, uj1, r, S0)
    phi2 = _heston_char_fn(u, T, kappa, theta, sigma, rho, v0, b2, uj2, r, S0)

    log_K = np.log(strikes)[:, None]                 # (n_strikes, 1)
    phase = np.exp(-1j * u[None, :] * log_K)          # (n_strikes, n_nodes)

    integrand1 = np.real(phase * phi1[None, :] / (1j * u[None, :]))
    integrand2 = np.real(phase * phi2[None, :] / (1j * u[None, :]))

    P1 = 0.5 + (integrand1 @ w) / np.pi
    P2 = 0.5 + (integrand2 @ w) / np.pi

    return S0 * np.exp(-q * T) * P1 - strikes * np.exp(-r * T) * P2


class HestonPricer:
    """theta = (v0, kappa, theta, sigma, rho) - spot variance, mean-reversion
    speed, long-run variance, vol-of-vol, spot/vol correlation."""

    n_params = 5
    param_names = ["v0", "kappa", "theta", "sigma", "rho"]

    def price_grid(self, theta: np.ndarray) -> np.ndarray:
        v0, kappa, th, sigma, rho = (float(x) for x in theta)
        strikes = strikes_for_spot(SPOT)
        prices = np.empty((len(MATURITIES), len(strikes)))
        for i, T in enumerate(MATURITIES):
            prices[i, :] = heston_call_price(v0, kappa, th, sigma, rho, T, strikes, RATE, DIV, SPOT)
        return prices

    @staticmethod
    def feller_satisfied(v0, kappa, theta, sigma, rho) -> bool:
        """2*kappa*theta > sigma^2 keeps the variance process away from zero
        (so it stays a valid CIR process). Sampled parameter sets that violate
        this are rejected in data.py, not silently priced anyway."""
        return 2 * kappa * theta > sigma ** 2


class RoughBergomiPricer:
    """Stub - NOT implemented in v1. ... (see src/pricers.py for the full
    Monte Carlo implementation plan in the docstring)."""

    n_params = 4
    param_names = ["xi0", "nu", "rho", "H"]

    def price_grid(self, theta: np.ndarray) -> np.ndarray:
        raise NotImplementedError(
            "RoughBergomiPricer.price_grid is a stub - see the class docstring "
            "for the Monte Carlo plan needed to implement it."
        )


PRICERS = {"bs": BSPricer, "heston": HestonPricer, "rough_bergomi": RoughBergomiPricer}