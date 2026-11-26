"""Markovian-lifted rough Heston pricer.

Classical Heston (pricers.HestonPricer) has one variance factor V_t that is
itself a Markov (CIR) process. Rough Heston replaces that with a fractional
Volterra equation

    V_t = v0 + integral_0^t K_H(t-s) * kappa * (theta - V_s) ds
             + integral_0^t K_H(t-s) * nu * sqrt(V_s) dB_s

where K_H(t) = t^(H-1/2) / Gamma(H+1/2), H in (0, 0.5), is a fractional
kernel. This V_t is NOT Markov on its own - its whole past matters, not just
its current value - which is exactly what makes "rough volatility" rough and
expensive to simulate directly.

The Markovian lift (Abi Jaber & El Euch 2019, "Lifting the Heston model") is
the standard fix: approximate the kernel by a finite sum of exponentials,

    K_H(t)  ~=  K_H^n(t) = sum_{i=1}^n c_i * exp(-x_i * t)

Plugging that into the Volterra equation and differentiating factor-by-factor
turns one non-Markov scalar process V_t into n coupled, genuinely Markov
factors U_t^1 .. U_t^n:

    V_t  =  v0 + sum_i c_i * U_t^i
    dU_t^i = ( -x_i * U_t^i + kappa * (theta - V_t) ) dt + nu * sqrt(V_t) dB_t,   U_0^i = 0

The joint process (U^1, ..., U^n) IS Markov (each factor's own drift only
needs the current state), even though the V_t you read off it behaves like a
rough process for n large enough and (c_i, x_i) well chosen. That's the
"lifting": trade one hard infinite-dimensional (non-Markov) problem for one
easy finite-dimensional (Markov) one.

This module does NOT attempt the semi-closed-form Riccati-ODE pricer that
exists for this model in the literature (it is correct but easy to get subtly
wrong without the paper open). Instead it prices by Monte Carlo simulation of
the finite factor system above - slower, but every line is independently
checkable, and it is the standard practical fallback used for lifted/rough
Heston when n is not tiny. See docs/10_markovian_heston.md for the full,
line-by-line walkthrough.
"""
"""Markovian-lifted rough Heston: symbols, equations, and a worked numerical example.

This file prices a rough Heston model by replacing the fractional kernel with
five exponential factors, then simulating those factors. It does not use the
Riccati closed form. The numbers below are from a real run of the same
formulas, with 4 paths instead of 40_000 so the arrays fit on the page.

Variance is not Markov:

    V_t = v0
        + integral_0^t K_H(t-s) * kappa * (theta - V_s) ds
        + integral_0^t K_H(t-s) * nu * sqrt(V_s) dB_s

    K_H(t) = t^(H - 1/2) / Gamma(H + 1/2)

Symbol table (example values used in the walkthrough)
    V_t     spot variance at time t; starts at 0.04
    v0      variance at time 0; spot volatility is sqrt(v0) = 0.20
    kappa   mean-reversion speed; example 1.5
    theta   long-run variance; in code this is `th`, not the whole parameter vector; example 0.04
    nu      volatility of variance; example 0.30
    rho     correlation of the spot shock and the variance shock; example -0.70
    H       Hurst index; rough means H < 1/2; example 0.10
    K_H(t)  fractional kernel above
    c_i     non-negative weight of exponential factor i; 5 of them
    x_i     decay rate of exponential factor i; 5 of them
    U^i_t   Markov factor i; starts at 0; array shape (n_paths, 5)
    B       Brownian motion driving variance; one shock, shared by all factors
    W       spot Brownian motion, Corr(W, B) = rho; built from B and an independent Z
    S_t     spot; S_0 = 100 in this project

Kernel approximation and lift:

    K_H(t) ~= sum_{i=1}^{n} c_i * exp(-x_i * t)
    V_t     = v0 + sum_{i=1}^{n} c_i * U^i_t
    dU^i_t  = (-x_i * U^i_t + kappa * (theta - V_t)) dt + nu * sqrt(V_t) dB_t

The code does not Euler-step the -x_i*U^i term. It uses the exact exponential
decay and treats the shared forcing dF as constant over the step:

    U^i(t+dt) = U^i(t) * exp(-x_i*dt) + dF * (1 - exp(-x_i*dt)) / (x_i*dt)

Worked kernel values
    H = 0.5 -> Gamma(H+1/2) = Gamma(1) = 1, and K_H(t) = 1 at every t.
    H = 0.1, Gamma(0.6) ~= 1.489
    t = [0.01, 0.1, 1.0] -> K_H = [4.237, 1.687, 0.672]

Worked 5-factor fit, H=0.1, t in [0.001, 2]
    x = [0.025, 0.529, 11.180, 236.44, 5000.0]
    c = [0.310, 0.669, 2.597, 7.348, 221.89]
    relative L2 error on 60 collocation points ~= 0.034

Worked one-step state, 4 paths, T=0.1, dt=0.005
    V starts at [0.04, 0.04, 0.04, 0.04]
    after one step, path 0 factors ~= [5.33e-4, 5.33e-4, 5.19e-4, 3.13e-4, 2.1e-5]
    four spots after one step ~= [99.33, 100.49, 100.68, 100.85]

References
    El Euch and Rosenbaum, rough Heston.
    Abi Jaber and El Euch, "Lifting the Heston model" (2019), exponential-sum lift.
    Lord, Koekkoek, and Van Dijk (2010), floor variance at 0 before the square root.
"""
import numpy as np
from scipy.optimize import nnls
from scipy.special import gamma as gamma_fn

from .grid import MATURITIES, SPOT, RATE, DIV, strikes_for_spot


def fractional_kernel(t: np.ndarray, H: float) -> np.ndarray:
    """K_H(t) = t^(H-1/2) / Gamma(H+1/2). H=0.5 gives K_H(t)=1 (the classical,
    non-rough Heston kernel - a sanity check used in the test suite)."""
    t = np.asarray(t, dtype=float)
    return t ** (H - 0.5) / gamma_fn(H + 0.5)


def fit_markovian_nodes(H: float, n_factors: int, t_min: float = 1e-3, t_max: float = 2.0,
                         n_colloc: int = 60):
    """Approximate K_H(t) ~= sum_i c_i * exp(-x_i * t) on [t_min, t_max].

    x_i (decay rates): fixed geometrically between 0.05/t_max and 5/t_min, so
    the n factors split the maturity range into n "memory horizons" from
    short-lived (fast-decaying, large x_i) to long-lived (slow-decaying, small
    x_i) - the standard choice in this literature, since a pure least-squares
    fit over BOTH c_i and x_i is a much harder non-convex problem for little
    extra accuracy. The 0.05/5 multipliers (rather than the "textbook" 1/1)
    widen the node range beyond [1/t_max, 1/t_min]: fit_markovian_nodes is
    also asked to approximate the FLAT kernel at H=0.5 (see
    test_markovian_heston.py), which decaying exponentials only track well if
    at least one node decays much slower than 1/t_max - verified empirically
    (see docs/10_markovian_heston.md) to keep the relative L2 fit error under
    5% for every H this project uses, at n_factors=5.

    c_i (weights): solved by non-negative least squares (scipy.optimize.nnls)
    against K_H evaluated on `n_colloc` log-spaced collocation points. Weights
    are constrained >= 0 because each factor's contribution to variance must
    stay a non-negative combination (V_t = v0 + sum c_i U_i has to be
    interpretable as a variance).

    Returns (c, x), each shape (n_factors,), plus the fit's own relative L2
    error so callers (and tests) can check the approximation is actually
    good, not just "ran without crashing".
    """
    x = np.geomspace(0.05 / t_max, 5.0 / t_min, n_factors)
    t_colloc = np.geomspace(t_min, t_max, n_colloc)

    target = fractional_kernel(t_colloc, H)                      # (n_colloc,)
    basis = np.exp(-t_colloc[:, None] * x[None, :])               # (n_colloc, n_factors)

    c, _ = nnls(basis, target)
    approx = basis @ c
    rel_err = np.linalg.norm(approx - target) / np.linalg.norm(target)
    return c, x, rel_err


class MarkovianHestonPricer:
    """theta = (v0, kappa, theta, nu, rho, H).

    Same five Heston parameters as pricers.HestonPricer (spot variance,
    mean-reversion speed, long-run variance, vol-of-vol, spot/vol
    correlation) plus H, the Hurst exponent of the fractional kernel.
    H=0.5 is "not rough" (recovers classical Heston, up to MC noise and the
    finite-n kernel-fit error - see test_markovian_heston.py); H well below
    0.5 (this project's box: 0.05-0.45) is where the short-maturity skew
    steepens the way real equity-index markets' skew does and classical
    Heston cannot reproduce.
    """

    n_params = 6
    param_names = ["v0", "kappa", "theta", "nu", "rho", "H"]

    def __init__(self, n_factors: int = 5, n_paths: int = 40_000, steps_per_year: int = 200,
                 seed: int | None = None):
        """Configures the Monte Carlo pricer: `n_factors` lifted
        mean-reverting factors approximating the fractional kernel,
        `n_paths` simulated price paths, `steps_per_year` time-discretization
        steps, and a `seed` for reproducible (and, when reused across calls,
        variance-reduced) random draws."""
        self.n_factors = n_factors
        self.n_paths = n_paths
        self.steps_per_year = steps_per_year
        self.seed = seed

    def simulate_terminal_prices(self, theta, T: float, rng=None, spot: float = SPOT) -> np.ndarray:
        """Euler-Maruyama simulation of the n-factor lifted system out to
        maturity T. Returns an (n_paths,) array of simulated S_T.

        `spot` defaults to this project's own fixed canonical SPOT (100.0,
        from grid.py) - the convention price_grid (below) and the rest of
        this project's training pipeline use. Pass a real market spot
        explicitly (as calibration.py does) when pricing against real
        strikes - this was a real bug caught on live data: with `spot`
        silently fixed at 100 regardless of the caller's actual strikes,
        every simulated path landed nowhere near a real ~$700 strike, so
        every computed price came out as exactly 0.0 (see
        docs/18_fixes_and_diff.md).

        Full-truncation scheme (Lord, Koekkoek & Van Dijk 2010, the standard
        fix for Heston-family Euler schemes): wherever V_t is used - in the
        sqrt() diffusion terms and in the factors' own mean-reversion drift -
        it is first floored at 0 (`v_pos` below). The factors U_t^i
        themselves are allowed to go negative (only their weighted sum V_t
        needs to stay non-negative).

        The fastest factor's decay rate x_i can be large (short memory
        horizons are the whole point of the lift), so plain explicit Euler on
        `-x_i * U_i * dt` is numerically stiff and blows up once x_i*dt is not
        small. Each factor's OWN decay is instead stepped with its exact
        exponential solution, treating the shared forcing increment dF (the
        mean-reversion pull + the diffusion shock, identical across factors)
        as constant over the step - unconditionally stable for any x_i, and
        exact in the dt -> 0 limit:

            U_i(t+dt) = U_i(t) * exp(-x_i*dt)
                        + dF * (1 - exp(-x_i*dt)) / (x_i*dt)
        """
        v0, kappa, th, nu, rho, H = (float(p) for p in theta)
        rng = np.random.default_rng(self.seed) if rng is None else rng

        c, x, _ = fit_markovian_nodes(H, self.n_factors, t_max=max(T, 2.0))

        n_steps = max(10, int(self.steps_per_year * T))
        dt = T / n_steps
        sqrt_dt = np.sqrt(dt)

        z = x * dt                                      # (n_factors,) stiffness per factor
        decay = np.exp(-z)
        weight = np.where(z > 1e-8, -np.expm1(-z) / z, 1.0)   # (1-e^-z)/z, stable near z=0

        n = self.n_paths
        U = np.zeros((n, self.n_factors))          # U_t^1 .. U_t^n, all paths
        log_S = np.full(n, np.log(spot))

        for _ in range(n_steps):
            V = v0 + U @ c                           # (n,) current variance per path
            v_pos = np.maximum(V, 0.0)
            sqrt_v = np.sqrt(v_pos)

            dB = rng.standard_normal(n) * sqrt_dt
            dZ = rng.standard_normal(n) * sqrt_dt
            dW = rho * dB + np.sqrt(max(1.0 - rho ** 2, 0.0)) * dZ

            # Every factor shares the SAME forcing increment dF (one driving
            # Brownian motion gets split across n memory horizons, not n
            # independent ones) and the same mean-reversion pressure
            # kappa*(theta - V); only the decay rate x_i differs per factor.
            dF = kappa * (th - v_pos) * dt + nu * sqrt_v * dB     # (n,)
            U = U * decay[None, :] + dF[:, None] * weight[None, :]

            log_S = log_S + (RATE - DIV - 0.5 * v_pos) * dt + sqrt_v * dW

        return np.exp(log_S)

    def price_at_strikes(self, theta, T: float, strikes: np.ndarray, rng=None,
                          spot: float = SPOT) -> np.ndarray:
        """Call prices for ARBITRARY strikes at one maturity T - the general
        building block price_grid (below) is just one fixed-grid special
        case of. Added so calibration.py can price a real market chain's
        own (possibly irregular) strikes/maturities directly, instead of
        being limited to this project's fixed 8x11 grid.py contract grid.

        `spot` must match the scale of `strikes` - see simulate_terminal_prices's
        own docstring for the real bug this parameter fixes."""
        strikes = np.asarray(strikes, dtype=float)
        S_T = self.simulate_terminal_prices(theta, T, rng=rng, spot=spot)
        payoffs = np.maximum(S_T[:, None] - strikes[None, :], 0.0)   # (n_paths, n_strikes)
        return np.exp(-RATE * T) * payoffs.mean(axis=0)

    def price_grid(self, theta: np.ndarray) -> np.ndarray:
        """price_grid(theta) -> (8, 11) call prices, same interface as every
        other pricer in pricers.py. One Monte Carlo run per maturity bucket
        (the factor simulation genuinely depends on T through its number of
        steps and kernel fit range); all 11 strikes at that maturity reuse
        the same simulated S_T paths, since only the payoff differs."""
        strikes = strikes_for_spot(SPOT)
        prices = np.empty((len(MATURITIES), len(strikes)))
        rng = np.random.default_rng(self.seed)
        for i, T in enumerate(MATURITIES):
            prices[i, :] = self.price_at_strikes(theta, T, strikes, rng=rng)
        return prices