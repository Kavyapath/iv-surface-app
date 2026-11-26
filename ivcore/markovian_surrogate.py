"""Trains a SurrogateNet to approximate MarkovianHestonPricer: theta (6
params: v0, kappa, theta, nu, rho, H) -> the same (8, 11) implied-vol grid
every other pricer in this project trains against (src.grid).

Why this module exists, instead of just reusing data.py/train.py directly:
those two already generalize to ANY pricer in pricers.PRICERS (SurrogateNet's
architecture only cares about n_params/n_outputs), but PRICERS/BOUNDS live in
grid.py/pricers.py and are shared by every other saved artifact in this
project - adding a 6-parameter entry there would be a global change for a
model this project treats as a separate, newer experiment. This module is
the same recipe (sample theta -> price_grid -> implied_vol -> Scalers ->
SurrogateNet, trained with Adam/MSE exactly like train.py), self-contained,
so short_term_test2.ipynb can build/train/save a Markovian-Heston surrogate
without touching any other model's artifacts or bounds.

The one real difference from data.generate_dataset: MarkovianHestonPricer
prices by Monte Carlo (markovian_heston.py), not a closed form, so pricing
one theta is orders of magnitude slower than classical Heston's
characteristic-function pricer. Dataset generation here defaults to a much
smaller n_samples and a deliberately CHEAP MarkovianHestonPricer (few
factors/paths/steps) - good enough for a surrogate trained to the few-vol-
point accuracy real market calibration needs, not a research-grade MC
pricer. See short_term_test2.ipynb for the actual runtime tradeoff made.
"""
from dataclasses import dataclass
import warnings

import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader

from .calibrate import _residual_and_jac_fns, _check_bounds
from .data import Scalers
from .grid import MATURITIES, LOG_STRIKES, N_MATURITIES, N_STRIKES, SPOT, strikes_for_spot
from .implied_vol import implied_vol
from .markovian_heston import MarkovianHestonPricer
from .model import SurrogateNet, TrainedSurrogate

# Same box as calibration.CALIBRATION_BOUNDS (v0, kappa, theta, nu, rho, H) -
# kept in sync deliberately so a surrogate trained here and a direct
# Monte-Carlo calibration (calibration.py) are fitting the same parameter
# space, just with two different objective functions.
PARAM_NAMES = ["v0", "kappa", "theta", "nu", "rho", "H"]
BOUNDS_LOW = np.array([0.001, 0.05, 0.001, 0.05, -0.99, 0.05])
BOUNDS_HIGH = np.array([0.80, 5.0, 0.80, 2.0, -0.01, 0.49])


def generate_markovian_dataset(n_samples: int, pricer: MarkovianHestonPricer, seed: int = 0,
                                 max_attempts_factor: int = 5):
    """Samples theta uniformly in the box above, prices it with `pricer`
    (a MarkovianHestonPricer instance - pass one configured with cheap
    n_factors/n_paths/steps_per_year for dataset generation), and keeps
    only samples where every one of the 88 implied-vol cells converged.
    Returns (theta_raw, iv_grid), same shapes as data.generate_dataset.

    No Feller-style rejection here (unlike data._sample_theta for classical
    Heston): the Markovian lift's full-truncation Euler scheme is defined
    for any theta in the box (variance is floored, not required to stay
    strictly positive analytically), so every draw is price-able; some
    still get dropped below if Monte Carlo noise pushes a price outside
    its own no-arbitrage bounds (implied_vol returns NaN for that cell).
    """
    rng = np.random.default_rng(seed)
    strikes = strikes_for_spot(SPOT)

    thetas, ivs = [], []
    attempts = 0
    max_attempts = n_samples * max_attempts_factor

    while len(thetas) < n_samples and attempts < max_attempts:
        attempts += 1
        theta = rng.uniform(BOUNDS_LOW, BOUNDS_HIGH)
        prices = pricer.price_grid(theta)
        iv = implied_vol(prices, SPOT, strikes[None, :], MATURITIES[:, None])

        if np.isfinite(iv).all():
            thetas.append(theta)
            ivs.append(iv)

    if len(thetas) < n_samples:
        raise RuntimeError(
            f"only generated {len(thetas)}/{n_samples} valid markovian samples after "
            f"{attempts} attempts - the MC pricer may be too noisy at these settings."
        )

    return np.stack(thetas), np.stack(ivs)


@dataclass
class MarkovianTrainResult:
    surrogate: TrainedSurrogate
    val_rmse_vol_pts: float
    max_cell_err: float


def train_markovian_surrogate(theta_raw: np.ndarray, iv_grid: np.ndarray, epochs: int = 150,
                                val_frac: float = 0.2, seed: int = 0) -> MarkovianTrainResult:
    """Same training recipe as train.train_one_model (Adam + MSE on a
    min-max-scaled theta / per-cell-standardized IV grid), just taking an
    already-generated (theta_raw, iv_grid) pair directly instead of calling
    data.generate_dataset (which only knows about pricers.PRICERS)."""
    n = len(theta_raw)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_val = int(round(n * val_frac))
    val_idx, train_idx = idx[:n_val], idx[n_val:]
    theta_train, iv_train = theta_raw[train_idx], iv_grid[train_idx]
    theta_val, iv_val = theta_raw[val_idx], iv_grid[val_idx]

    scalers = Scalers.fit(theta_train, iv_train)

    X_train = torch.as_tensor(scalers.scale_theta(theta_train), dtype=torch.float32)
    Y_train = torch.as_tensor(scalers.scale_iv(iv_train).reshape(len(iv_train), -1), dtype=torch.float32)
    X_val = torch.as_tensor(scalers.scale_theta(theta_val), dtype=torch.float32)
    Y_val = torch.as_tensor(scalers.scale_iv(iv_val).reshape(len(iv_val), -1), dtype=torch.float32)

    loader = DataLoader(TensorDataset(X_train, Y_train), batch_size=32, shuffle=True)

    net = SurrogateNet(n_params=len(PARAM_NAMES))
    optimizer = torch.optim.Adam(net.parameters())
    loss_fn = torch.nn.MSELoss()

    val_rmse_vol_pts = float("nan")
    max_cell_err = float("nan")
    for _ in range(epochs):
        net.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = loss_fn(net(xb), yb)
            loss.backward()
            optimizer.step()

        net.eval()
        with torch.no_grad():
            val_pred_scaled = net(X_val).numpy()
        val_pred_iv = scalers.unscale_iv(val_pred_scaled.reshape(-1, N_MATURITIES, N_STRIKES))
        val_rmse_vol_pts = float(np.sqrt(np.mean((val_pred_iv - iv_val) ** 2)))
        max_cell_err = float(np.max(np.abs(val_pred_iv - iv_val)))

    surrogate = TrainedSurrogate(net, scalers, "markovian", PARAM_NAMES)
    return MarkovianTrainResult(surrogate=surrogate, val_rmse_vol_pts=val_rmse_vol_pts, max_cell_err=max_cell_err)


def calibrate_markovian(surrogate: TrainedSurrogate, target_iv: np.ndarray, n_starts: int = 8,
                         seed: int = 0) -> dict:
    """Fits the Markovian-lifted rough Heston surrogate's theta to a target
    implied-vol surface.

    Same bounded-least-squares recipe as `calibrate.calibrate` (multi-start
    search with the surrogate's own autograd Jacobian, `method="trf"` with
    `bounds=(low, high)` so the surrogate is never evaluated outside the box
    it was trained on), but against this module's own `BOUNDS_LOW`/
    `BOUNDS_HIGH` since the markovian model isn't registered in
    `grid.BOUNDS`. Reuses `calibrate.py`'s `_residual_and_jac_fns`/
    `_check_bounds` helpers rather than duplicating that logic.

    `target_iv` must already be mapped onto this project's fixed
    (MATURITIES, LOG_STRIKES) grid - the same convention used for the
    classical Heston surrogate - since the network only ever saw thetas
    trained on that fixed grid.
    """
    low, high, names = BOUNDS_LOW, BOUNDS_HIGH, PARAM_NAMES
    target_flat = np.asarray(target_iv, dtype=float).reshape(-1)

    from scipy.optimize import least_squares
    fun, jac = _residual_and_jac_fns(surrogate, target_flat)

    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_starts):
        theta0 = rng.uniform(low, high)
        try:
            result = least_squares(fun, theta0, jac=jac, method="trf", bounds=(low, high),
                                     xtol=1e-12, ftol=1e-12)
        except Exception as e:
            warnings.warn(f"LM start from theta0={theta0} raised {type(e).__name__}: {e} - skipping this start.")
            continue
        rmse = float(np.sqrt(np.mean(result.fun ** 2)))
        if best is None or rmse < best["rmse"]:
            best = dict(theta_hat=result.x, rmse=rmse)

    if best is None:
        raise RuntimeError("every LM start failed to converge - check the target surface.")

    theta_hat = _check_bounds(best["theta_hat"], low, high, names)
    fitted_surface = surrogate.predict_iv(theta_hat)
    residual = fitted_surface - target_iv
    overall_rmse = float(np.sqrt(np.mean(residual ** 2)))
    per_maturity_rmse = np.sqrt(np.mean(residual ** 2, axis=1))

    return dict(theta_hat=theta_hat, fitted_surface=fitted_surface,
                rmse=overall_rmse, per_maturity_rmse=per_maturity_rmse)


def map_quotes_to_grid(strike: np.ndarray, maturity_years: np.ndarray, iv: np.ndarray,
                        spot: float) -> np.ndarray:
    """Maps real (strike, maturity, iv) option quotes onto this project's
    fixed `(MATURITIES, LOG_STRIKES)` grid - the exact two-stage
    interpolation (moneyness within an expiry, then across the two
    bracketing expiries) `short_term_test2.ipynb` builds inline for its
    live SPY chain. Pulled out here (rather than left as notebook-only
    code) so `bootstrap_calibrate_markovian` below can re-run it on each
    resample without duplicating the logic, and so it's unit-testable on
    its own. Cells outside a given expiry's observed moneyness window
    flat-extrapolate (`np.interp`'s default), same as the notebook.
    """
    strike = np.asarray(strike, dtype=float)
    maturity_years = np.asarray(maturity_years, dtype=float)
    iv = np.asarray(iv, dtype=float)

    T_list = np.array(sorted(np.unique(maturity_years)))
    iv_by_exp = np.empty((len(T_list), N_STRIKES))
    for n, T in enumerate(T_list):
        mask = maturity_years == T
        k = np.log(strike[mask] / spot)
        order = np.argsort(k)
        iv_by_exp[n] = np.interp(LOG_STRIKES, k[order], iv[mask][order])

    market_iv = np.empty((N_MATURITIES, N_STRIKES))
    for i, T in enumerate(MATURITIES):
        j = np.searchsorted(T_list, T)
        if j == 0 or j == len(T_list):
            jj = 0 if j == 0 else len(T_list) - 1
            market_iv[i] = iv_by_exp[jj]
            continue
        a = (T - T_list[j - 1]) / (T_list[j] - T_list[j - 1])
        market_iv[i] = (1 - a) * iv_by_exp[j - 1] + a * iv_by_exp[j]
    return market_iv


@dataclass
class BootstrapCalibrationResult:
    theta_hat_median: np.ndarray    # (n_params,) median theta_hat across bootstrap resamples
    theta_hat_samples: np.ndarray    # (n_ok, n_params) every successful resample's theta_hat
    theta_ci_low: np.ndarray          # (n_params,) 2.5th percentile per parameter
    theta_ci_high: np.ndarray          # (n_params,) 97.5th percentile per parameter
    frac_on_boundary: np.ndarray        # (n_params,) fraction of resamples pinned at a bound
    rmse_median: float
    n_ok: int                              # resamples that actually converged (<= n_boot)


def bootstrap_calibrate_markovian(surrogate: TrainedSurrogate, strike: np.ndarray,
                                   maturity_years: np.ndarray, iv: np.ndarray, spot: float,
                                   n_boot: int = 50, n_starts: int = 4,
                                   seed: int = 0) -> BootstrapCalibrationResult:
    """Answers "how stable is theta_hat" instead of reporting one point
    estimate: resamples the live quotes WITH REPLACEMENT (per expiry, so
    every resample keeps the full moneyness spread - resampling pooled
    across expiries could by chance drop an entire expiry's worth of
    points), re-maps each resample onto the grid (`map_quotes_to_grid`),
    and recalibrates (`calibrate_markovian`) on it. The spread of the
    resulting `theta_hat` distribution is the actual answer to "is this a
    stable fit to the smile's shape, or an artifact of which ~30 strikes
    happened to be liquid today" - a single calibration run can't tell you
    that by itself.

    `frac_on_boundary` - how often each parameter gets pinned at
    BOUNDS_LOW/BOUNDS_HIGH across resamples - is the key diagnostic for
    `calibrate_markovian`'s own "projecting back onto bounds" warning: if a
    parameter sits on the edge in EVERY resample regardless of which
    points were dropped, the smile itself (at these maturities, this
    short-dated) just doesn't move that parameter - widening the box would
    chase box edges in an under-identified direction, not fix anything.
    If it's only pinned in some resamples, the single original calibration
    run was closer to "unlucky which points were sampled" and widening the
    box (with more surrogate training data in the new region) is more
    likely to actually help - see the module docstring and
    docs/18_fixes_and_diff.md.
    """
    strike = np.asarray(strike, dtype=float)
    maturity_years = np.asarray(maturity_years, dtype=float)
    iv = np.asarray(iv, dtype=float)
    T_list = np.unique(maturity_years)
    idx_by_T = [np.flatnonzero(maturity_years == T) for T in T_list]

    rng = np.random.default_rng(seed)
    thetas, rmses = [], []
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(idx_T, size=len(idx_T), replace=True) for idx_T in idx_by_T])
        grid_b = map_quotes_to_grid(strike[idx], maturity_years[idx], iv[idx], spot)
        try:
            cal = calibrate_markovian(surrogate, grid_b, n_starts=n_starts, seed=seed + b + 1)
        except RuntimeError:
            continue
        thetas.append(cal["theta_hat"])
        rmses.append(cal["rmse"])

    if not thetas:
        raise RuntimeError("every bootstrap resample failed to calibrate - check the input quotes.")

    thetas = np.stack(thetas)
    on_boundary = np.isclose(thetas, BOUNDS_LOW, atol=1e-6) | np.isclose(thetas, BOUNDS_HIGH, atol=1e-6)

    return BootstrapCalibrationResult(
        theta_hat_median=np.median(thetas, axis=0),
        theta_hat_samples=thetas,
        theta_ci_low=np.percentile(thetas, 2.5, axis=0),
        theta_ci_high=np.percentile(thetas, 97.5, axis=0),
        frac_on_boundary=on_boundary.mean(axis=0),
        rmse_median=float(np.median(rmses)),
        n_ok=len(thetas),
    )
