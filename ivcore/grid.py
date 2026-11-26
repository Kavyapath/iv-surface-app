"""Fixed contract grid and parameter boxes shared by every module.

Changing anything here invalidates every saved artifact (the network's output
layer and the calibration box are both tied to these exact values).
"""
import numpy as np

MATURITIES = np.array([0.1, 0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.0])
LOG_STRIKES = np.round(np.linspace(-0.2, 0.2, 11), 10)  # -0.2, -0.16, ..., 0.2

SPOT = 100.0
RATE = 0.0
DIV = 0.0

N_MATURITIES = len(MATURITIES)          # 8
N_STRIKES = len(LOG_STRIKES)            # 11
N_GRID = N_MATURITIES * N_STRIKES       # 88


def strikes_for_spot(spot: float = SPOT) -> np.ndarray:
    """K = S * exp(k) for each log-strike k in the contract grid."""
    return spot * np.exp(LOG_STRIKES)


# Parameter boxes. "low"/"high" define both the sampling box for training data
# and the box calibration is expected to stay inside (see calibrate.py).
BS_BOUNDS = dict(
    names=[f"sigma_{i}" for i in range(N_MATURITIES)],
    low=np.full(N_MATURITIES, 0.05),
    high=np.full(N_MATURITIES, 0.80),
)

HESTON_BOUNDS = dict(
    names=["v0", "kappa", "theta", "sigma", "rho"],
    low=np.array([0.01, 0.1, 0.01, 0.05, -0.95]),
    high=np.array([0.25, 3.0, 0.25, 1.0, -0.05]),
)

BOUNDS = {"bs": BS_BOUNDS, "heston": HESTON_BOUNDS}
