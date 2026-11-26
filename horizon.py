"""Fits each pricer directly to real, live option quotes and grades it
against held-out real quotes for the days right after the fit window.

This module backs the "Horizon calibration test" mode. Given a ticker and a
cutoff X (in days), it downloads every real listed expiration out to
X + test_window_days, fits each model's own parameters using only the
quotes expiring within X days ("train"), and then checks how well that fit
predicts the market's own real, already-quoted implied vol for the
contracts expiring in the X..X+test_window_days window ("test") - a
same-day, all-real-market generalization check. There is no historical or
synthetic data anywhere in this module: "predicting the next few days"
means evaluating a model fit on near-dated contracts against real
longer-dated contracts the live chain already quotes today.

It does not reuse `pricing.py`'s grid-based `calibrate_to_market`, because
the trained surrogate networks only output implied vol on 8 fixed, widely
spaced maturities (36.5-730 days apart by 70-110 days). That fixed grid is
far too coarse for a user-chosen, typically much shorter X-day cutoff and
test window, so this module instead calibrates each pricer's real pricing
function directly against the raw (strike, maturity, market_iv) points:
  - "Flat BS": a single implied-vol number with no term structure at all -
    see `fit_flat_bs` for why this is the deliberate baseline the other two
    models are judged against.
  - Heston: `ivcore.pricers.heston_call_price`, a closed-form quadrature
    pricer fast enough to calibrate directly with a finite-difference
    Jacobian.
  - Markovian: `ivcore.markovian_heston.MarkovianHestonPricer`, a Monte
    Carlo pricer - see `fit_markovian_direct` for how simulation noise in
    its finite-difference Jacobian is controlled.
"""
import time
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from ivcore.grid import HESTON_BOUNDS
from ivcore.implied_vol import implied_vol
from ivcore.markovian_heston import MarkovianHestonPricer
from ivcore.markovian_surrogate import BOUNDS_HIGH as MARKOVIAN_HIGH, BOUNDS_LOW as MARKOVIAN_LOW
from ivcore.pricers import heston_call_price

RATE, DIV = 0.0, 0.0
_IV_PENALTY = 2.0  # residual (vol points) substituted when a model price violates no-arbitrage bounds


def default_moneyness_grid(moneyness_band_pct: float = 10.0, n_strikes: int = 11) -> np.ndarray:
    """Builds the log-moneyness axis used to plot this feature's own
    surfaces: `n_strikes` points evenly spaced across +/- `moneyness_band_pct`
    around spot. Kept separate from (and narrower than) the main app's
    project-wide +/-20% grid, which was sized for long-dated contracts, not
    the short-dated ones this feature typically tests - see
    `fetch_chain_window` for why that distinction matters."""
    band = moneyness_band_pct / 100.0
    return np.log(1.0 + np.linspace(-band, band, n_strikes))


def fetch_chain_window(ticker: str, max_days: int, n_strikes_per_expiry: int = 12,
                        min_days: int = 1, moneyness_band_pct: float = 10.0,
                        attempts: int = 6, delay: float = 5.0) -> tuple[float, pd.DataFrame]:
    """Downloads every real listed call expiration for `ticker` between
    `min_days` and `max_days` days from today (not capped to a fixed number
    of expirations, since this feature needs the full set of near-dated
    contracts up to the test window's far edge), keeping up to
    `n_strikes_per_expiry` liquid quotes per expiration near strikes evenly
    spaced within +/- `moneyness_band_pct` of spot. Retries on transient
    fetch failures the same way `pricing.fetch_option_chain` does.

    `moneyness_band_pct` is deliberately narrower than the main app's
    +/-20% band: at the short maturities (a few days to a few weeks) this
    feature typically uses, a strike that far from spot is either so deep
    in the money that its quoted price is almost pure intrinsic value (bid/
    ask noise on a sliver of time value inflates its "implied vol" to
    nonsense levels) or so deep out of the money it is a near-worthless,
    unreliably-quoted contract. Narrowing the band to where short-dated
    contracts are actually liquid is what keeps this feature's RMSE
    meaningful rather than dominated by garbage tail quotes.

    Returns `(spot, points_df)` where `points_df` has columns `strike`,
    `maturity_days`, `maturity_years`, `iv`, `expiry`.
    """
    import yfinance as yf

    last_err: Exception | None = None
    for attempt in range(attempts):
        try:
            tk = yf.Ticker(ticker)
            hist = tk.history(period="5d")
            if hist.empty:
                raise ValueError(f"no price history returned for ticker={ticker!r}")
            spot = float(hist["Close"].iloc[-1])

            now = datetime.now(timezone.utc)
            exps = []
            for exp in tk.options:
                exp_date = datetime.strptime(exp, "%Y-%m-%d").replace(tzinfo=timezone.utc)
                days = (exp_date - now).days
                if min_days <= days <= max_days:
                    exps.append((exp, days))
            if not exps:
                raise ValueError(
                    f"no listed expirations between {min_days} and {max_days} days out for "
                    f"{ticker!r} - widen the horizon window or the test window."
                )

            band = moneyness_band_pct / 100.0
            target_strikes = spot * (1.0 + np.linspace(-band, band, n_strikes_per_expiry))
            points = []
            for exp, days in exps:
                calls = tk.option_chain(exp).calls
                calls = calls[calls["volume"].fillna(0) >= 1].copy()
                if calls.empty:
                    continue
                picked = sorted({(calls["strike"] - k).abs().idxmin() for k in target_strikes})
                for _, row in calls.loc[picked].iterrows():
                    iv = float(row["impliedVolatility"])
                    if iv > 0:
                        points.append(dict(strike=float(row["strike"]), maturity_days=days,
                                            maturity_years=days / 365.0, iv=iv, expiry=exp))

            if not points:
                raise ValueError(f"no liquid call quotes found for ticker={ticker!r} in this window")
            df = pd.DataFrame(points).drop_duplicates(subset=["strike", "expiry"])
            df = df.sort_values(["maturity_days", "strike"]).reset_index(drop=True)
            return spot, df
        except Exception as e:  # noqa: BLE001 - yfinance raises several unrelated exception types
            last_err = e
            if attempt < attempts - 1:
                time.sleep(delay)
    assert last_err is not None
    raise last_err


def split_by_horizon(points_df: pd.DataFrame, x_days: int,
                      test_window_days: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Splits `points_df` into a train set (real contracts expiring within
    `x_days`) and a test set (real contracts expiring in
    `(x_days, x_days + test_window_days]`) - the held-out window each
    model's extrapolation is graded against."""
    train = points_df[points_df["maturity_days"] <= x_days].reset_index(drop=True)
    test = points_df[(points_df["maturity_days"] > x_days)
                      & (points_df["maturity_days"] <= x_days + test_window_days)].reset_index(drop=True)
    return train, test


def _safe_iv(prices: np.ndarray, spot: float, strikes: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Inverts model call prices to implied vol, returning NaN for any price
    that falls outside the no-arbitrage bounds `implied_vol` can invert."""
    return implied_vol(prices, spot, strikes, T, RATE, DIV)


def rmse(predicted_iv: np.ndarray, actual_iv: np.ndarray) -> float:
    """Root-mean-squared error between predicted and actual implied vol,
    ignoring any NaN entries in `predicted_iv` (NaN-safe via `nanmean`) so a
    single contract whose model price falls outside no-arbitrage bounds
    doesn't silently turn the whole metric into NaN. Returns NaN only if
    there is no data, or every prediction is invalid - see `valid_fraction`
    for surfacing how many contracts actually failed to invert."""
    predicted_iv = np.asarray(predicted_iv, dtype=float)
    actual_iv = np.asarray(actual_iv, dtype=float)
    if predicted_iv.size == 0 or not np.isfinite(predicted_iv).any():
        return float("nan")
    return float(np.sqrt(np.nanmean((predicted_iv - actual_iv) ** 2)))


def valid_fraction(predicted_iv: np.ndarray) -> float:
    """Fraction of `predicted_iv` entries that are a valid, finite implied
    vol (i.e. did not fail to invert - see `rmse`'s docstring for why that
    can happen)."""
    predicted_iv = np.asarray(predicted_iv, dtype=float)
    if predicted_iv.size == 0:
        return float("nan")
    return float(np.mean(np.isfinite(predicted_iv)))


# ---------------------------------------------------------------------------
# Flat Black-Scholes: the "no term structure" baseline.
# ---------------------------------------------------------------------------

@dataclass
class FlatBSResult:
    """A single flat implied-vol number: the fitted "model" for the flat-BS
    baseline."""
    sigma: float


def fit_flat_bs(train_points: pd.DataFrame) -> FlatBSResult:
    """Fits the flat-BS baseline by averaging the training quotes' implied
    vol - no optimization needed, since a flat-vol model's IV is the same
    number at every strike and maturity by construction.

    This is deliberately the crudest possible model: a flat curve has no
    term structure to extrapolate, so it has zero ability to generalize
    past its own calibration window. It exists as the honest floor Heston
    and the Markovian model should beat on the held-out test window; if
    they can't, their extra structure isn't earning its keep on this real
    instrument today.
    """
    if train_points.empty:
        raise ValueError("no training-window quotes - lower X or widen the chain window.")
    return FlatBSResult(sigma=float(train_points["iv"].mean()))


def predict_flat_bs(result: FlatBSResult, maturity_days: np.ndarray) -> np.ndarray:
    """Returns the flat-BS baseline's constant IV, broadcast to one value
    per entry in `maturity_days`."""
    return np.full(len(np.atleast_1d(maturity_days)), result.sigma)


# ---------------------------------------------------------------------------
# Heston: direct calibration against real points (closed-form quadrature).
# ---------------------------------------------------------------------------

HESTON_PARAM_NAMES = list(HESTON_BOUNDS["names"])
HESTON_LOW = np.asarray(HESTON_BOUNDS["low"], dtype=float)
HESTON_HIGH = np.asarray(HESTON_BOUNDS["high"], dtype=float)


@dataclass
class HestonDirectResult:
    """Fitted Heston parameters and the in-sample RMSE they achieved."""
    theta_hat: np.ndarray
    train_rmse: float


def _heston_model_iv(theta: np.ndarray, points: pd.DataFrame, spot: float) -> np.ndarray:
    """Prices every contract in `points` under Heston with parameters
    `theta` and inverts each price back to implied vol, grouping contracts
    by maturity so `heston_call_price` can be called once per maturity."""
    points = points.reset_index(drop=True)
    v0, kappa, th, sigma, rho = (float(x) for x in theta)
    out = np.empty(len(points))
    for T, group in points.groupby("maturity_years"):
        strikes = group["strike"].to_numpy()
        prices = heston_call_price(v0, kappa, th, sigma, rho, T, strikes, RATE, DIV, spot)
        out[group.index.to_numpy()] = _safe_iv(prices, spot, strikes, T)
    return out


def fit_heston_direct(train_points: pd.DataFrame, spot: float, n_starts: int = 8,
                       seed: int = 0) -> HestonDirectResult:
    """Fits Heston's 5 parameters directly to `train_points`' real market IV
    by multi-start bounded least-squares (the same `method="trf"` recipe
    used throughout this project), keeping the best of `n_starts` random
    starting points inside the parameter box."""
    from scipy.optimize import least_squares

    if train_points.empty:
        raise ValueError("no training-window quotes - lower X or widen the chain window.")
    market_iv = train_points["iv"].to_numpy()

    def fun(theta: np.ndarray) -> np.ndarray:
        model_iv = _heston_model_iv(theta, train_points, spot)
        return np.where(np.isfinite(model_iv), model_iv - market_iv, _IV_PENALTY)

    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_starts):
        theta0 = rng.uniform(HESTON_LOW, HESTON_HIGH)
        result = least_squares(fun, theta0, method="trf", bounds=(HESTON_LOW, HESTON_HIGH),
                                xtol=1e-10, ftol=1e-10)
        r = float(np.sqrt(np.mean(result.fun ** 2)))
        if best is None or r < best[1]:
            best = (result.x, r)

    assert best is not None
    return HestonDirectResult(theta_hat=best[0], train_rmse=best[1])


def predict_heston_direct(result: HestonDirectResult, points: pd.DataFrame, spot: float) -> np.ndarray:
    """Evaluates a fitted Heston model at the (strike, maturity) pairs in
    `points`, returning predicted implied vol for each."""
    return _heston_model_iv(result.theta_hat, points, spot)


# ---------------------------------------------------------------------------
# Markovian-lifted rough Heston: direct calibration via Monte Carlo pricing.
# ---------------------------------------------------------------------------

MARKOVIAN_PARAM_NAMES = ["v0", "kappa", "theta", "nu", "rho", "H"]


@dataclass
class MarkovianDirectResult:
    """Fitted Markovian-rough-Heston parameters and the in-sample RMSE they
    achieved."""
    theta_hat: np.ndarray
    train_rmse: float


def _markovian_model_iv(theta: np.ndarray, points: pd.DataFrame, spot: float,
                         pricer: MarkovianHestonPricer) -> np.ndarray:
    """Prices every contract in `points` by Monte Carlo under the Markovian
    rough-Heston model with parameters `theta`, and inverts each price back
    to implied vol.

    `pricer` is never given an explicit `rng=`, so every price call reseeds
    from its own fixed `pricer.seed` (see `MarkovianHestonPricer.
    simulate_terminal_prices`) and reuses identical simulated paths. That is
    the "common random numbers" variance-reduction trick: it makes Monte
    Carlo noise cancel between nearby theta evaluations instead of
    swamping the optimizer's finite-difference Jacobian with fresh
    simulation noise on every call.
    """
    points = points.reset_index(drop=True)
    out = np.empty(len(points))
    for T, group in points.groupby("maturity_years"):
        strikes = group["strike"].to_numpy()
        prices = pricer.price_at_strikes(theta, T, strikes, spot=spot)
        out[group.index.to_numpy()] = _safe_iv(prices, spot, strikes, T)
    return out


def fit_markovian_direct(train_points: pd.DataFrame, spot: float, n_starts: int = 3,
                          n_factors: int = 4, n_paths: int = 3000, steps_per_year: int = 60,
                          max_nfev: int = 60, seed: int = 0) -> MarkovianDirectResult:
    """Fits the Markovian rough-Heston model's 6 parameters directly to
    `train_points`' real market IV, by the same bounded least-squares
    recipe as `fit_heston_direct` but against a Monte Carlo pricer instead
    of a closed-form one.

    Each of the `n_starts` random restarts builds its own
    `MarkovianHestonPricer` (with a distinct seed, for common random
    numbers within that restart - see `_markovian_model_iv`). `max_nfev`
    caps the optimizer's total function evaluations per restart, since
    Monte Carlo pricing is orders of magnitude slower than a closed-form
    or surrogate-network evaluation and needs an explicit bound to stay
    interactive in an app.
    """
    from scipy.optimize import least_squares

    if train_points.empty:
        raise ValueError("no training-window quotes - lower X or widen the chain window.")
    market_iv = train_points["iv"].to_numpy()

    rng = np.random.default_rng(seed)
    best = None
    for start in range(n_starts):
        pricer = MarkovianHestonPricer(n_factors=n_factors, n_paths=n_paths,
                                        steps_per_year=steps_per_year, seed=seed + start)

        def fun(theta: np.ndarray, pricer=pricer) -> np.ndarray:
            model_iv = _markovian_model_iv(theta, train_points, spot, pricer)
            return np.where(np.isfinite(model_iv), model_iv - market_iv, _IV_PENALTY)

        theta0 = rng.uniform(MARKOVIAN_LOW, MARKOVIAN_HIGH)
        result = least_squares(fun, theta0, method="trf", bounds=(MARKOVIAN_LOW, MARKOVIAN_HIGH),
                                xtol=1e-8, ftol=1e-8, max_nfev=max_nfev)
        r = float(np.sqrt(np.mean(result.fun ** 2)))
        if best is None or r < best[1]:
            best = (result.x, r, pricer)

    assert best is not None
    theta_hat, train_rmse, _ = best
    return MarkovianDirectResult(theta_hat=theta_hat, train_rmse=train_rmse)


def predict_markovian_direct(result: MarkovianDirectResult, points: pd.DataFrame, spot: float,
                              n_factors: int = 4, n_paths: int = 3000, steps_per_year: int = 60,
                              seed: int = 0) -> np.ndarray:
    """Evaluates a fitted Markovian rough-Heston model at the (strike,
    maturity) pairs in `points` by Monte Carlo, returning predicted implied
    vol for each. Builds a fresh `MarkovianHestonPricer` with the given
    simulation settings rather than reusing a fit-time pricer, so prediction
    settings (e.g. more paths for a cleaner final surface) can differ from
    fit-time ones."""
    pricer = MarkovianHestonPricer(n_factors=n_factors, n_paths=n_paths,
                                    steps_per_year=steps_per_year, seed=seed)
    return _markovian_model_iv(result.theta_hat, points, spot, pricer)


# ---------------------------------------------------------------------------
# Surfaces for plotting: one row per real maturity actually present, each
# row on a shared log-moneyness axis so predicted and market rows line up.
# ---------------------------------------------------------------------------

def market_surface(points_df: pd.DataFrame, spot: float,
                    log_moneyness: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Builds a plottable market-IV surface from raw quotes: for each real
    maturity present in `points_df`, interpolates that maturity's smile
    (flat-extrapolated beyond the quoted strikes) onto `log_moneyness`
    (defaults to `default_moneyness_grid()`). Returns
    `(maturity_days_array, grid)` where `grid[i]` is the i'th maturity's
    smile on that shared axis."""
    if log_moneyness is None:
        log_moneyness = default_moneyness_grid()
    T_list = np.array(sorted(points_df["maturity_days"].unique()))
    grid = np.empty((len(T_list), len(log_moneyness)))
    for i, T in enumerate(T_list):
        sub = points_df[points_df["maturity_days"] == T].sort_values("strike")
        k = np.log(sub["strike"].to_numpy() / spot)
        grid[i] = np.interp(log_moneyness, k, sub["iv"].to_numpy())
    return T_list, grid


def predict_surface_at_maturities(model_key: str, fit_result, maturity_days: np.ndarray, spot: float,
                                   log_moneyness: np.ndarray | None = None, **kwargs) -> np.ndarray:
    """Evaluates a fitted model (`fit_result` from `fit_direct`) at the
    given `maturity_days` and the same `log_moneyness` axis `market_surface`
    uses, producing a directly comparable predicted grid. `kwargs` carries
    prediction-time settings (e.g. Markovian's `n_factors`/`n_paths`); only
    the keys each model's own `predict_*` function accepts are forwarded, so
    a caller can safely reuse the same kwargs dict passed to `fit_direct`
    even though that dict also has fit-only settings (e.g. `n_starts`)."""
    if log_moneyness is None:
        log_moneyness = default_moneyness_grid()
    strikes = spot * np.exp(log_moneyness)
    maturity_days = np.asarray(maturity_days, dtype=float)
    points = pd.DataFrame({
        "strike": np.tile(strikes, len(maturity_days)),
        "maturity_days": np.repeat(maturity_days, len(strikes)),
    })
    points["maturity_years"] = points["maturity_days"] / 365.0

    if model_key == "bs":
        flat = predict_flat_bs(fit_result, points["maturity_days"].to_numpy())
    elif model_key == "heston":
        flat = predict_heston_direct(fit_result, points, spot)
    else:
        flat = predict_markovian_direct(
            fit_result, points, spot, n_factors=kwargs.get("n_factors", 4),
            n_paths=kwargs.get("n_paths", 3000), steps_per_year=kwargs.get("steps_per_year", 60),
            seed=kwargs.get("seed", 0),
        )
    return flat.reshape(len(maturity_days), len(strikes))


def fit_direct(model_key: str, train_points: pd.DataFrame, spot: float, **kwargs):
    """Dispatches to the right `fit_*` function for `model_key` ("bs",
    "heston", or "markovian"), forwarding fit-time settings from `kwargs`
    (restarts, Monte Carlo path/step counts, optimizer evaluation cap)."""
    if model_key == "bs":
        return fit_flat_bs(train_points)
    if model_key == "heston":
        return fit_heston_direct(train_points, spot, n_starts=kwargs.get("n_starts", 8),
                                  seed=kwargs.get("seed", 0))
    if model_key == "markovian":
        return fit_markovian_direct(
            train_points, spot, n_starts=kwargs.get("n_starts", 3),
            n_factors=kwargs.get("n_factors", 4), n_paths=kwargs.get("n_paths", 3000),
            steps_per_year=kwargs.get("steps_per_year", 60), max_nfev=kwargs.get("max_nfev", 60),
            seed=kwargs.get("seed", 0),
        )
    raise ValueError(f"unknown model_key={model_key!r}")


def predict_direct(model_key: str, fit_result, points: pd.DataFrame, spot: float, **kwargs) -> np.ndarray:
    """Dispatches to the right `predict_*` function for `model_key`,
    evaluating an already-fitted model at the (strike, maturity) pairs in
    `points`."""
    if model_key == "bs":
        return predict_flat_bs(fit_result, points["maturity_days"].to_numpy())
    if model_key == "heston":
        return predict_heston_direct(fit_result, points, spot)
    if model_key == "markovian":
        return predict_markovian_direct(
            fit_result, points, spot, n_factors=kwargs.get("n_factors", 4),
            n_paths=kwargs.get("n_paths", 3000), steps_per_year=kwargs.get("steps_per_year", 60),
            seed=kwargs.get("seed", 0),
        )
    raise ValueError(f"unknown model_key={model_key!r}")


__all__ = [
    "fetch_chain_window", "split_by_horizon", "rmse", "valid_fraction", "default_moneyness_grid",
    "FlatBSResult", "fit_flat_bs", "predict_flat_bs",
    "HestonDirectResult", "HESTON_PARAM_NAMES", "fit_heston_direct", "predict_heston_direct",
    "MarkovianDirectResult", "MARKOVIAN_PARAM_NAMES", "fit_markovian_direct", "predict_markovian_direct",
    "market_surface", "predict_surface_at_maturities", "fit_direct", "predict_direct",
]
