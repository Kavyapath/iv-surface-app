"""The surrogate network: theta -> 88 implied vols. A fast, differentiable
approximation to price_grid + implied_vol, trained once offline (train.py) and
then used purely as a forward model inside calibration's optimizer (calibrate.py)
- never fit directly on a "price -> parameters" regression task.
"""
import numpy as np
import torch
import torch.nn as nn

from .data import Scalers
from .grid import N_MATURITIES, N_STRIKES, N_GRID, MATURITIES, LOG_STRIKES


class SurrogateNet(nn.Module):
    """4 hidden layers, 30 units, ELU, linear output - matches the paper's
    vanilla network exactly (Horvath, Muguruza, Tomas 2019)."""

    def __init__(self, n_params: int, n_outputs: int = N_GRID, hidden: int = 30, n_hidden_layers: int = 4):
        super().__init__()
        layers = []
        in_dim = n_params
        for _ in range(n_hidden_layers):
            layers += [nn.Linear(in_dim, hidden), nn.ELU()]
            in_dim = hidden
        layers += [nn.Linear(in_dim, n_outputs)]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Runs the network: (batch, n_params) scaled parameters in,
        (batch, n_outputs) scaled implied-vol predictions out."""
        return self.net(x)


def scale_theta_torch(theta_raw: torch.Tensor, theta_min: torch.Tensor, theta_max: torch.Tensor) -> torch.Tensor:
    """Linearly rescales raw parameters into [-1, 1] using the training
    data's min/max, the same normalization the network was trained with."""
    span = torch.where(theta_max > theta_min, theta_max - theta_min, torch.ones_like(theta_max))
    return 2.0 * (theta_raw - theta_min) / span - 1.0


def unscale_iv_torch(iv_scaled: torch.Tensor, iv_mean: torch.Tensor, iv_std: torch.Tensor) -> torch.Tensor:
    """Inverts the network's output normalization, turning its scaled
    output back into implied vol in real units."""
    return iv_scaled * iv_std + iv_mean


class TrainedSurrogate:
    """Bundles the network with its scalers and the grid it was trained on, so
    a saved artifacts/model_<name>.pt is fully self-describing: anyone loading
    it later knows exactly what theta layout and IV grid it expects, without
    having to match source-code versions by hand."""

    def __init__(self, net: SurrogateNet, scalers: Scalers, model_name: str, param_names: list):
        self.net = net
        self.scalers = scalers
        self.model_name = model_name
        self.param_names = param_names

    def predict_iv(self, theta_raw: np.ndarray) -> np.ndarray:
        """theta_raw -> (8, 11) implied-vol surface. Deterministic (eval mode,
        no dropout/batchnorm in this architecture to begin with)."""
        self.net.eval()
        theta_t = torch.as_tensor(self.scalers.scale_theta(np.asarray(theta_raw, dtype=float)), dtype=torch.float32)
        with torch.no_grad():
            out_scaled = self.net(theta_t.unsqueeze(0)).squeeze(0).numpy()
        return self.scalers.unscale_iv(out_scaled.reshape(N_MATURITIES, N_STRIKES))

    def predict_iv_torch(self, theta_raw: torch.Tensor) -> torch.Tensor:
        """Differentiable version for calibration's Jacobian: theta_raw (n_params,)
        torch tensor in, (88,) flat torch tensor out, autograd-connected end to end.
        Dtype/device follow theta_raw (calibrate.py runs this in float64)."""
        dtype, device = theta_raw.dtype, theta_raw.device
        theta_min = torch.as_tensor(self.scalers.theta_min, dtype=dtype, device=device)
        theta_max = torch.as_tensor(self.scalers.theta_max, dtype=dtype, device=device)
        iv_mean = torch.as_tensor(self.scalers.iv_mean.reshape(-1), dtype=dtype, device=device)
        iv_std = torch.as_tensor(self.scalers.iv_std.reshape(-1), dtype=dtype, device=device)

        theta_scaled = scale_theta_torch(theta_raw, theta_min, theta_max)
        out_scaled = self.net(theta_scaled.unsqueeze(0)).squeeze(0)
        return unscale_iv_torch(out_scaled, iv_mean, iv_std)

    def save(self, path: str) -> None:
        """Saves the network's weights together with its scalers, parameter
        names, and the contract grid it was trained on, into a single
        self-describing checkpoint file at `path`."""
        torch.save(
            dict(
                state_dict=self.net.state_dict(),
                n_params=self.net.net[0].in_features,
                scalers=self.scalers.to_dict(),
                model_name=self.model_name,
                param_names=self.param_names,
                maturities=MATURITIES,
                log_strikes=LOG_STRIKES,
            ),
            path,
        )

    @classmethod
    def load(cls, path: str) -> "TrainedSurrogate":
        """Loads a `TrainedSurrogate` saved by `save()`, rejecting the
        checkpoint if it was trained on a different contract grid than the
        one this codebase currently uses (a mismatch would silently make
        every prediction meaningless)."""
        ckpt = torch.load(path, weights_only=False)
        net = SurrogateNet(n_params=ckpt["n_params"])
        net.load_state_dict(ckpt["state_dict"])
        net.eval()
        if not np.array_equal(ckpt["maturities"], MATURITIES) or not np.array_equal(ckpt["log_strikes"], LOG_STRIKES):
            raise ValueError(
                f"{path} was trained on a different contract grid than src.grid's current "
                "MATURITIES/LOG_STRIKES - retrain before using this artifact."
            )
        scalers = Scalers.from_dict(ckpt["scalers"])
        return cls(net, scalers, ckpt["model_name"], ckpt["param_names"])