"""Black-Scholes call pricing and implied-volatility inversion.

Every pricer in pricers.py produces call prices on the fixed contract grid;
this module turns those prices back into implied vols, which is the only
thing the network ever sees as a training label.
"""
import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq

_EPS = 1e-12


def bs_call_price(S, K, T, r, q, sigma):
    """European call price, Black-Scholes-Merton. Fully vectorized: S, K, T, r,
    q, sigma may be scalars or broadcastable arrays."""
    S, K, T, r, q, sigma = (np.asarray(x, dtype=float) for x in (S, K, T, r, q, sigma))
    sqrtT = np.sqrt(np.maximum(T, _EPS))
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * sqrtT)
        d2 = d1 - sigma * sqrtT
    return S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


def bs_vega(S, K, T, r, q, sigma):
    """d(call price)/d(sigma), vectorized the same way as bs_call_price."""
    S, K, T, r, q, sigma = (np.asarray(x, dtype=float) for x in (S, K, T, r, q, sigma))
    sqrtT = np.sqrt(np.maximum(T, _EPS))
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * sqrtT)
    return S * np.exp(-q * T) * norm.pdf(d1) * sqrtT


def no_arbitrage_bounds(S, K, T, r, q):
    """[lower, upper] a European call price must lie strictly inside. A price
    outside this band has no implied vol (would require sigma=0 or sigma=inf)."""
    S, K, T, r, q = (np.asarray(x, dtype=float) for x in (S, K, T, r, q))
    lower = np.maximum(S * np.exp(-q * T) - K * np.exp(-r * T), 0.0)
    upper = S * np.exp(-q * T)
    return lower, upper


def brenner_subrahmanyam_guess(price, S, K, T):
    """Closed-form ATM-vol approximation (Brenner & Subrahmanyam, 1988), used
    only as the Newton starting point below - not itself accurate off-ATM."""
    price, S, K, T = (np.asarray(x, dtype=float) for x in (price, S, K, T))
    guess = price / (0.4 * S * np.sqrt(np.maximum(T, _EPS)))
    return np.clip(guess, 1e-3, 3.0)


def implied_vol_scalar(price, S, K, T, r=0.0, q=0.0, lo=1e-5, hi=5.0):
    """Single-cell implied vol via Brent's method on a guaranteed bracket.
    Returns NaN if price is outside no-arbitrage bounds or Brent fails to
    bracket a root (both treated as "this cell did not converge")."""
    lower, upper = no_arbitrage_bounds(S, K, T, r, q)
    if not (lower + _EPS < price < upper - _EPS):
        return np.nan

    def f(sigma):
        return bs_call_price(S, K, T, r, q, sigma) - price

    try:
        f_lo, f_hi = f(lo), f(hi)
        if f_lo * f_hi > 0:
            return np.nan
        return brentq(f, lo, hi, xtol=1e-10, rtol=1e-12, maxiter=200)
    except Exception:
        return np.nan


def implied_vol(prices, S, K, T, r=0.0, q=0.0, tol=1e-8, max_iter=50):
    """Vectorized implied vol: Brenner-Subrahmanyam start, then Newton-Raphson
    (closed-form vega, quadratic convergence) across the whole array at once;
    any cell that fails to converge falls back to the robust scalar Brent
    solver above. NaN means "this cell did not converge" (spec requirement:
    fail the sample rather than silently return a wrong number).

    prices, K, T broadcast against each other (e.g. prices (8,11), K (11,),
    T (8,1)); S, r, q are scalars.
    """
    prices = np.asarray(prices, dtype=float)
    K = np.broadcast_to(K, prices.shape).astype(float)
    T = np.broadcast_to(T, prices.shape).astype(float)

    lower, upper = no_arbitrage_bounds(S, K, T, r, q)
    valid = (prices > lower + _EPS) & (prices < upper - _EPS)

    clipped_price = np.clip(prices, lower + _EPS, upper - _EPS)
    sigma = brenner_subrahmanyam_guess(clipped_price, S, K, T)

    for _ in range(max_iter):
        price_est = bs_call_price(S, K, T, r, q, sigma)
        vega = bs_vega(S, K, T, r, q, sigma)
        vega_safe = np.where(vega < 1e-8, 1e-8, vega)
        sigma = np.clip(sigma - (price_est - prices) / vega_safe, 1e-5, 5.0)

    converged = np.abs(bs_call_price(S, K, T, r, q, sigma) - prices) < tol
    iv = np.where(valid & converged, sigma, np.nan)

    # Brent fallback for valid-but-unconverged cells (rare: deep OTM/ITM, near
    # the arbitrage boundary, or a poor Newton start).
    need_fallback = valid & ~converged
    for idx in np.argwhere(need_fallback):
        idx = tuple(idx)
        iv[idx] = implied_vol_scalar(prices[idx], S, K[idx], T[idx], r, q)

    return iv