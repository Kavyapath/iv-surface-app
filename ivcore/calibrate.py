"""Calibrates a trained surrogate network's input parameters (theta) to a
target implied-vol surface.

Given a quoted (or model) implied-vol grid, `calibrate()` searches for the
theta that makes the surrogate's predicted surface match it as closely as
possible, using bounded least-squares with the network's own exact autograd
Jacobian (not a finite-difference approximation). Also runnable as a CLI:
`python -m ivcore.calibrate --model {bs,heston} --target artifacts/target_iv.npy`.
"""
import argparse
import os
import warnings

import numpy as np
import torch
from scipy.optimize import least_squares

from .grid import BOUNDS, N_MATURITIES, N_STRIKES
from .model import TrainedSurrogate

_BOUND_TOL = 1e-3  # relative-to-box-width tolerance for "sitting on a bound"


def _residual_and_jac_fns(surrogate: TrainedSurrogate, target_flat: np.ndarray):
    """Builds the `fun(theta) -> residual` and `jac(theta) -> Jacobian`
    callables that `scipy.optimize.least_squares` needs, both evaluated
    through the surrogate's own autograd graph so the Jacobian is exact
    rather than a finite-difference approximation."""
    # float32 throughout, matching the network's own dtype: calling .double() on
    # the shared net here would mutate it in place and silently break any later
    # float32 predict_iv() call on the same TrainedSurrogate instance.
    target_t = torch.as_tensor(target_flat, dtype=torch.float32)

    def predict(theta_t: torch.Tensor) -> torch.Tensor:
        return surrogate.predict_iv_torch(theta_t)

    def fun(theta_np: np.ndarray) -> np.ndarray:
        theta_t = torch.as_tensor(theta_np, dtype=torch.float32)
        with torch.no_grad():
            pred = predict(theta_t)
        return (pred - target_t).numpy().astype(np.float64)

    def jac(theta_np: np.ndarray) -> np.ndarray:
        theta_t = torch.tensor(theta_np, dtype=torch.float32, requires_grad=True)
        J = torch.autograd.functional.jacobian(predict, theta_t)
        return J.detach().numpy().astype(np.float64)

    return fun, jac


def _check_bounds(theta_hat: np.ndarray, low: np.ndarray, high: np.ndarray, names: list) -> np.ndarray:
    """Validates a calibrated theta_hat against the surrogate's training box.

    The caller's optimizer already enforces `[low, high]` during the search
    (`method="trf", bounds=(low, high)`), so the surrogate is never evaluated
    outside the region it was trained on; the clip here is only a
    sub-float64-precision safety net for the optimizer's own tolerance, not a
    correctness-critical step. Also warns when a fitted parameter sits on the
    edge of that box, since that usually means the true optimum lies outside
    it and the fit should be treated as extrapolation rather than a fully
    trustworthy calibration."""
    outside = (theta_hat < low) | (theta_hat > high)
    if outside.any():
        bad = [names[i] for i in np.where(outside)[0]]
        warnings.warn(f"calibration left the training box for {bad} - projecting back onto bounds; "
                       f"treat this fit as extrapolation, not a trustworthy calibration.")
        theta_hat = np.clip(theta_hat, low, high)

    span = high - low
    on_bound = (np.abs(theta_hat - low) < _BOUND_TOL * span) | (np.abs(theta_hat - high) < _BOUND_TOL * span)
    if on_bound.any():
        bad = [names[i] for i in np.where(on_bound)[0]]
        warnings.warn(f"calibrated parameter(s) {bad} sit on the edge of the training box - "
                       f"the true optimum may lie outside it.")
    return theta_hat


def calibrate(surrogate: TrainedSurrogate, target_iv: np.ndarray, model: str, n_starts: int = 8, seed: int = 0) -> dict:
    """Fits theta to `target_iv` by running bounded least-squares from
    `n_starts` random starting points inside the parameter box and keeping
    the best result. Returns a dict with the fitted `theta_hat`, the
    surrogate's predicted surface at that theta, the overall RMSE in vol
    points, and the per-maturity RMSE breakdown."""
    bounds = BOUNDS[model]
    low, high, names = bounds["low"], bounds["high"], bounds["names"]
    target_flat = np.asarray(target_iv, dtype=float).reshape(-1)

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
        raise RuntimeError("every LM start failed to converge - check the target surface and model choice.")

    theta_hat = _check_bounds(best["theta_hat"], low, high, names)
    fitted_surface = surrogate.predict_iv(theta_hat)
    residual = fitted_surface - target_iv
    overall_rmse = float(np.sqrt(np.mean(residual ** 2)))
    per_maturity_rmse = np.sqrt(np.mean(residual ** 2, axis=1))  # (8,)

    out = dict(theta_hat=theta_hat, fitted_surface=fitted_surface,
               rmse=overall_rmse, per_maturity_rmse=per_maturity_rmse)

    if model == "heston":
        v0, kappa, theta_lr, sigma, rho = theta_hat
        out["v0"], out["theta"] = v0, theta_lr
        print(f"[heston] spot variance v0={v0:.4f}  long-run variance theta={theta_lr:.4f}")

    return out


def main():
    parser = argparse.ArgumentParser(description="Calibrate theta to a target implied-vol surface.")
    parser.add_argument("--model", choices=list(BOUNDS), required=True)
    parser.add_argument("--target", type=str, required=True, help="path to an (8, 11) .npy implied-vol surface")
    parser.add_argument("--n-starts", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--artifacts-dir", type=str, default=os.path.join(os.path.dirname(__file__), "..", "artifacts"))
    args = parser.parse_args()

    path = os.path.join(args.artifacts_dir, f"model_{args.model}.pt")
    surrogate = TrainedSurrogate.load(path)
    target_iv = np.load(args.target)
    if target_iv.shape != (N_MATURITIES, N_STRIKES):
        raise ValueError(f"target must have shape ({N_MATURITIES}, {N_STRIKES}), got {target_iv.shape}")

    result = calibrate(surrogate, target_iv, args.model, n_starts=args.n_starts, seed=args.seed)

    names = BOUNDS[args.model]["names"]
    print(f"theta_hat: " + ", ".join(f"{n}={v:.4f}" for n, v in zip(names, result["theta_hat"])))
    print(f"overall surface RMSE: {result['rmse']:.5f} vol points")
    print(f"per-maturity RMSE: {np.round(result['per_maturity_rmse'], 5)}")


if __name__ == "__main__":
    main()