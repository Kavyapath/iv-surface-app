"""Loads trained surrogate networks, fetches live option-chain data, and
calibrates each pricer's parameters to the market.

This module backs the "Calibrate to market" and "Manual parameter explorer"
modes of the IV Surface Explorer app. It wraps `ivcore` (the Black-Scholes/
Heston/Markovian pricers, their trained surrogate networks, and the
calibration routines) with the app-specific glue: which models are offered,
how to pull a live option chain from Alpaca, and how to turn that chain
into the fixed (maturity, strike) grid the surrogates expect.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import alpaca_data
from ivcore.calibrate import calibrate as _calibrate_bs_or_heston
from ivcore.grid import BOUNDS, LOG_STRIKES, MATURITIES, strikes_for_spot
from ivcore.markovian_surrogate import (
    BOUNDS_HIGH as _MARKOVIAN_HIGH,
    BOUNDS_LOW as _MARKOVIAN_LOW,
    PARAM_NAMES as _MARKOVIAN_PARAM_NAMES,
    calibrate_markovian as _calibrate_markovian,
    map_quotes_to_grid,
)
from ivcore.model import TrainedSurrogate

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"

# One entry per pricer this app exposes. `param_names`/`low`/`high` define
# both the box the calibration search is confined to and the range of the
# manual-explorer sliders.
MODELS = {
    "bs": dict(
        label="Black-Scholes (term structure)",
        param_names=list(BOUNDS["bs"]["names"]),
        low=np.asarray(BOUNDS["bs"]["low"], dtype=float),
        high=np.asarray(BOUNDS["bs"]["high"], dtype=float),
    ),
    "heston": dict(
        label="Heston",
        param_names=list(BOUNDS["heston"]["names"]),
        low=np.asarray(BOUNDS["heston"]["low"], dtype=float),
        high=np.asarray(BOUNDS["heston"]["high"], dtype=float),
    ),
    "markovian": dict(
        label="Markovian-lifted rough Heston",
        param_names=list(_MARKOVIAN_PARAM_NAMES),
        low=np.asarray(_MARKOVIAN_LOW, dtype=float),
        high=np.asarray(_MARKOVIAN_HIGH, dtype=float),
    ),
}


def load_surrogate(model_key: str) -> TrainedSurrogate:
    """Loads the trained surrogate network for `model_key` ("bs", "heston",
    or "markovian") from the app's bundled `artifacts/` folder. Raises
    `FileNotFoundError` with a clear message if that model hasn't been
    trained/exported into this app yet."""
    path = ARTIFACTS / f"model_{model_key}.pt"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - this app expects a trained model file here.")
    return TrainedSurrogate.load(str(path))


def fetch_option_chain(ticker: str, n_expirations: int, n_strikes: int, min_days_to_expiry: int,
                        max_days_to_expiry: int = 760) -> tuple[float, pd.DataFrame]:
    """Downloads a live call-option chain for `ticker` from Alpaca and
    picks, for each of the first `n_expirations` real listed expirations at
    least `min_days_to_expiry` days out, the `n_strikes` calls nearest a set
    of evenly log-moneyness-spaced target strikes (within the project's
    +/-20% grid band).

    `max_days_to_expiry` bounds the chain-snapshot query from above; the
    default (760 days) comfortably covers the surrogates' longest trained
    maturity (2 years = 730 days).

    Returns `(spot, points_df)` where `points_df` has one row per selected
    quote with columns `strike`, `maturity_years`, `iv`.
    """
    spot = alpaca_data.get_spot(ticker)
    strike_low = spot * np.exp(LOG_STRIKES.min())
    strike_high = spot * np.exp(LOG_STRIKES.max())
    chain = alpaca_data.fetch_call_snapshots(
        ticker, min_days=min_days_to_expiry, max_days=max_days_to_expiry,
        strike_low=strike_low, strike_high=strike_high,
    )
    chain = alpaca_data.mid_prices_to_iv(chain, spot)
    if chain.empty:
        raise ValueError(
            f"no invertible call quotes for {ticker!r} between {min_days_to_expiry} and "
            f"{max_days_to_expiry} days out - widen the window."
        )

    exps = sorted(chain["maturity_days"].unique())[:n_expirations]
    target_strikes = spot * np.exp(np.linspace(LOG_STRIKES.min(), LOG_STRIKES.max(), n_strikes))

    points = []
    for days in exps:
        sub = chain[chain["maturity_days"] == days]
        picked = sorted({(sub["strike"] - k).abs().idxmin() for k in target_strikes})
        for _, row in sub.loc[picked].iterrows():
            points.append({"strike": float(row["strike"]), "maturity_years": float(row["maturity_years"]),
                           "iv": float(row["iv"])})

    if not points:
        raise ValueError(f"no liquid call quotes found for ticker={ticker!r}")
    points_df = pd.DataFrame(points).drop_duplicates(subset=["strike", "maturity_years"])
    points_df = points_df.sort_values(["maturity_years", "strike"]).reset_index(drop=True)
    return spot, points_df


def market_iv_grid(points_df: pd.DataFrame, spot: float) -> np.ndarray:
    """Maps raw (strike, maturity, iv) quotes onto the project's fixed
    (MATURITIES, LOG_STRIKES) grid via maturity- and moneyness-interpolation,
    producing the (8, 11) array every surrogate was trained to predict."""
    return map_quotes_to_grid(
        points_df["strike"].to_numpy(), points_df["maturity_years"].to_numpy(),
        points_df["iv"].to_numpy(), spot,
    )


@dataclass
class CalibrationOutcome:
    """Result of fitting one pricer's parameters to a target IV grid."""
    theta_hat: np.ndarray
    fitted_surface: np.ndarray
    rmse: float
    per_maturity_rmse: np.ndarray


def calibrate_to_market(model_key: str, surrogate: TrainedSurrogate, market_iv: np.ndarray,
                         n_starts: int = 8, seed: int = 0) -> CalibrationOutcome:
    """Fits `model_key`'s surrogate parameters to the `market_iv` grid
    (an (8, 11) array in the project's fixed-grid layout) by multi-start
    bounded least-squares, and returns the fitted parameters, surface, and
    RMSE as a `CalibrationOutcome`."""
    if model_key == "markovian":
        out = _calibrate_markovian(surrogate, market_iv, n_starts=n_starts, seed=seed)
    else:
        out = _calibrate_bs_or_heston(surrogate, market_iv, model_key, n_starts=n_starts, seed=seed)
    return CalibrationOutcome(theta_hat=out["theta_hat"], fitted_surface=out["fitted_surface"],
                               rmse=out["rmse"], per_maturity_rmse=out["per_maturity_rmse"])


def predict_surface(surrogate: TrainedSurrogate, theta: np.ndarray) -> np.ndarray:
    """Evaluates a surrogate's predicted (8, 11) implied-vol surface at a
    given parameter vector `theta`, with no network call or calibration."""
    return surrogate.predict_iv(np.asarray(theta, dtype=float))


def strikes_for(spot: float) -> np.ndarray:
    """Converts the project's fixed log-moneyness grid into actual dollar
    strikes for a given spot price."""
    return strikes_for_spot(spot)


__all__ = [
    "MODELS", "MATURITIES", "LOG_STRIKES", "load_surrogate", "fetch_option_chain",
    "market_iv_grid", "CalibrationOutcome", "calibrate_to_market", "predict_surface",
    "strikes_for",
]
